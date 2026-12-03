
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include "vector.h"
#include "aligned_alloc.h"
#include <stdbool.h>
#include "layer.h"
#include <float.h>

#define INITIAL_HISTORY_CAPACITY 10
#define SPECTRAL_RADIUS_ITERATION 50

typedef struct reservoir_ctx{
    float forgetting_factor;
    float regularization;

    float *restrict feature_buffer;
    float *restrict rls_P;

    float *restrict rls_gain;
    float *restrict rls_P_phi;

}reservoir_ctx;

typedef struct RNN_ctx{
    size_t history_capacity;
    size_t history_size;
    size_t connection_count;

    float *restrict history_input;
    float *restrict history_state;      //organisation time-major : recurrent->history_state[t * n + neuron_index]
    float *restrict history_pre_activation;

    float *restrict history_gradient;

    float *restrict gradient_weights;
    float *restrict gradient_input_weights;
    float *restrict gradient_readout_weights;
    float *restrict gradient_bias;

    float *restrict pre_activation;
}RNN_ctx;

static bool checked_add_size(size_t a, size_t b, size_t *result){
    if (b > SIZE_MAX - a)
        return false;

    *result = a + b;
    return true;
}

static bool checked_mul_size(size_t a, size_t b, size_t *result){
    if (a != 0 && b > SIZE_MAX / a)
        return false;

    *result = a * b;
    return true;
}

static bool align32_checked(size_t n, size_t *result){
    if (n > SIZE_MAX - 31)
        return false;

    *result = (n + 31) & ~(size_t)31;
    return true;
}

static float randf_uniform(float lo, float hi){
    return lo + (hi - lo) * ((float)rand() / (float)RAND_MAX);
}

static int rand_uniform(int lo, int hi){
    return rand() % (hi - lo + 1) + lo;
}

static void *recurrent_aligned_alloc(size_t count, size_t element_size){
    size_t bytes;
    size_t aligned_bytes;

    if (!checked_mul_size(count, element_size, &bytes))
        return NULL;

    if (!align32_checked(bytes, &aligned_bytes))
        return NULL;

    /* Évite une allocation de taille nulle. */
    if (aligned_bytes == 0)
        aligned_bytes = 32;

    return aligned_malloc(aligned_bytes, 32);
}

static size_t random_poisson_degree(float lambda, size_t neuron_count){
    if (lambda <= 0.0f)
        return 0;

    const float threshold = expf(-lambda);
    float product = 1.0f;
    size_t degree = 0;

    while (product > threshold && degree < neuron_count) {
        product *= randf_uniform(0.0f, 1.0f);
        degree++;
    }

    return degree > 0 ? degree - 1 : 0;
}

static void recurrent_destroy(Layer_t layer){
    if (!layer)
        return;

    LayerRecurrent *recurrent = layer->impl;

    if (recurrent) {
        aligned_free(recurrent->connexion_start);
        aligned_free(recurrent->connexion);
        aligned_free(recurrent->weights);
        aligned_free(recurrent->input_weights);
        aligned_free(recurrent->readout_weights);
        aligned_free(recurrent->state);
        aligned_free(recurrent->next_state);

        recurrent->free_ctx(recurrent);


        free(recurrent);
    }

    free(layer);
}

static float spectral_radius_estimate(const LayerRecurrent *recurrent,size_t iterations){
    if (!recurrent || !recurrent->connexion_start ||
        !recurrent->connexion || !recurrent->weights ||
        recurrent->neuron_count == 0 || iterations == 0) {
        return NAN;
    }

    const size_t n = recurrent->neuron_count;

    double *v = malloc(n * sizeof(double));
    double *v_next = malloc(n * sizeof(double));

    if (!v || !v_next) {
        free(v);
        free(v_next);
        return NAN;
    }

    /* Initialisation du vecteur avec une norme non nulle. */
    double initial_norm = 0.0;

    for (size_t i = 0; i < n; ++i) {
        v[i] = (double)randf_uniform(-1.0f, 1.0f);

        if (!isfinite(v[i])) {
            free(v);
            free(v_next);
            return NAN;
        }

        initial_norm += v[i] * v[i];
    }

    initial_norm = sqrt(initial_norm);

    /* Cas improbable : vecteur initial nul. */
    if (!isfinite(initial_norm) || initial_norm < 1e-15) {
        for (size_t i = 0; i < n; ++i) {
            v[i] = 1.0 / sqrt((double)n);
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            v[i] /= initial_norm;
        }
    }

    double rho = 0.0;

    for (size_t it = 0; it < iterations; ++it) {

        /* v_next = W * v */
        for (size_t i = 0; i < n; ++i) {
            double acc = 0.0;

            const size_t start = recurrent->connexion_start[i];
            const size_t end = recurrent->connexion_start[i + 1];

            for (size_t k = start; k < end; ++k) {
                const size_t source = recurrent->connexion[k];

                if (source >= n || !isfinite(recurrent->weights[k])) {
                    free(v);
                    free(v_next);
                    return NAN;
                }

                acc += (double)recurrent->weights[k] * v[source];
            }

            if (!isfinite(acc)) {
                free(v);
                free(v_next);
                return NAN;
            }

            v_next[i] = acc;
        }

        /* Calcul de la norme du nouveau vecteur. */
        double norm_next = 0.0;

        for (size_t i = 0; i < n; ++i) {
            norm_next += v_next[i] * v_next[i];
        }

        norm_next = sqrt(norm_next);

        if (!isfinite(norm_next)) {
            free(v);
            free(v_next);
            return NAN;
        }

        /* Matrice nulle ou vecteur annulé. */
        if (norm_next < 1e-15) {
            rho = 0.0;
            break;
        }

        rho = norm_next;

        /* Normalisation pour éviter les débordements. */
        for (size_t i = 0; i < n; ++i) {
            v_next[i] /= norm_next;
        }

        double *tmp = v;
        v = v_next;
        v_next = tmp;
    }

    free(v);
    free(v_next);

    if (!isfinite(rho) || rho > FLT_MAX) {
        return NAN;
    }

    return (float)rho;
}

static bool recurrent_reserve_history(LayerRecurrent *layer){
    if (!layer){return false;}

    RNN_ctx* recurrent = layer->ctx;
    if (recurrent->history_size < recurrent->history_capacity) {return true;}

    size_t new_capacity = recurrent->history_capacity;
    if (new_capacity == 0) {new_capacity = INITIAL_HISTORY_CAPACITY;}
    new_capacity *= 2;

    size_t new_count;
    size_t old_count;
    size_t input_new_count;
    size_t input_old_count;

    if (!checked_mul_size(new_capacity,layer->neuron_count,&new_count)){
        return false;
    }

    if (!checked_mul_size(recurrent->history_size,layer->neuron_count,&old_count)){
        return false;
    }

    float *new_input_history = recurrent_aligned_alloc(input_new_count,sizeof(float));
    float *new_state = recurrent_aligned_alloc(new_count, sizeof(float));
    float *new_pre_activation = recurrent_aligned_alloc(new_count, sizeof(float));
    float *new_gradient = recurrent_aligned_alloc(new_count, sizeof(float));

    if (!new_input_history || !new_state || !new_pre_activation || !new_gradient) {
        aligned_free(new_input_history);
        aligned_free(new_state);
        aligned_free(new_pre_activation);
        aligned_free(new_gradient);
        return false;
    }

    memset(new_input_history, 0, input_new_count * sizeof(float));
    memset(new_state, 0, new_count * sizeof(float));
    memset(new_pre_activation, 0, new_count * sizeof(float));
    memset(new_gradient, 0, new_count * sizeof(float));

    if (old_count > 0) {
        memcpy(new_state, recurrent->history_state, old_count * sizeof(float));
        memcpy(new_pre_activation, recurrent->history_pre_activation,old_count * sizeof(float));
        memcpy(new_gradient, recurrent->history_gradient,old_count * sizeof(float));
    }
    if (input_old_count > 0) {
        memcpy(new_input_history, recurrent->history_input, input_old_count * sizeof(float));
    }

    aligned_free(recurrent->history_input);
    aligned_free(recurrent->history_state);
    aligned_free(recurrent->history_pre_activation);
    aligned_free(recurrent->history_gradient);

    recurrent->history_input = new_input_history;
    recurrent->history_state = new_state;
    recurrent->history_pre_activation = new_pre_activation;
    recurrent->history_gradient = new_gradient;
    recurrent->history_capacity = new_capacity;

    return true;
}

static void backward_layer_reservoir_rls(
    Layer_t layer,
    const float *output_gradient,
    float *input_gradient)
{
    (void)input_gradient;

    if (!layer || !layer->impl || !output_gradient){return;}

    LayerRecurrent *reservoir = layer->impl;
    reservoir_ctx* ctx = reservoir->ctx;
    const size_t N = reservoir->neuron_count + layer->input_size;
    const size_t M = layer->output_size;
    const float lambda = 1.0f;
    float *restrict P = ctx->rls_P;
    float *restrict W = reservoir->readout_weights;
    float *restrict r = ctx->feature_buffer;

    /*
     * Construction :
     * r = [1, state]
     */
    r[0] = 1.0f;

    memcpy(r + 1,reservoir->state,reservoir->neuron_count * sizeof(float));

    /*
     * tmp = P * r
     */
    float *tmp = alloca(N * sizeof(float));

    for (size_t i = 0; i < N; ++i) {
        float acc = 0.0f;
        const float *row = P + i * N;
        for (size_t j = 0; j < N; ++j) {
            acc += row[j] * r[j];
        }
        tmp[i] = acc;
    }

    /*
     * denom = lambda + rᵀ P r
     */
    float denom = lambda;
    for (size_t i = 0; i < N; ++i) {
        denom += r[i] * tmp[i];
    }

    if (fabsf(denom) < 1e-12f){return;}

    /*
     * k = tmp / denom
     */
    float *k = alloca(N * sizeof(float));
    const float inv_denom =1.0f / denom;

    for (size_t i = 0; i < N; ++i) {
        k[i] = tmp[i] * inv_denom;
    }

    /*
     * Mise à jour du readout
     *
     * W += k * errorᵀ
     *
     * W : M x N
     */
    for (size_t out = 0; out < M; ++out) {
        const float e = output_gradient[out];
        float *w = W + out * N;
        for (size_t i = 0; i < N; ++i) {
            w[i] -= k[i] * e;
        }
    }

    /*
     * P = (P - k rᵀ P)/lambda
     */

    float *rTP = alloca(N * sizeof(float));

    for (size_t j = 0; j < N; ++j) {
        float acc = 0.0f;
        for (size_t i = 0; i < N; ++i) {
            acc += r[i] * P[i * N + j];
        }

        rTP[j] = acc;
    }

    const float inv_lambda = 1.0f / lambda;

    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            P[i * N + j] =(P[i * N + j]- k[i] * rTP[j])* inv_lambda;
        }
    }

    memcpy(input_gradient,output_gradient,layer->input_size * sizeof(float));
}

void rnn_backward(
    Layer *layer,
    const float *restrict output_gradient,
    const float *restrict input_gradient
) {
    if (!layer || !output_gradient){return;}

    LayerRecurrent* recurrent = layer_get_impl(layer);
    if(!recurrent){return;}
    RNN_ctx* ctx = recurrent->ctx;
    if(!ctx){return;}

    size_t input_size = layer_get_input_size(layer);
    size_t output_size = layer_get_output_size(layer);
    const size_t N = recurrent->neuron_count;
    const size_t T = ctx->history_size;
    const size_t F = input_size + N;
    const float alpha = recurrent->leak_rate;

    if (T == 0){return;}

    // Reset parameter gradients
    memset(ctx->gradient_weights, 0,ctx->connection_count * sizeof(float));
    memset(ctx->gradient_input_weights, 0,N * input_size * sizeof(float));
    memset(ctx->gradient_readout_weights, 0,output_size * F * sizeof(float));
    memset(ctx->gradient_bias, 0,N * sizeof(float));
    memset(ctx->history_gradient, 0,T * N * sizeof(float));

    // Temporary buffer for activation gradients
    float *delta = recurrent_aligned_alloc(N,sizeof(float));
    float *gx = recurrent_aligned_alloc(N,sizeof(float));
    memcpy(delta,ctx->pre_activation,N);

    // Reverse temporal traversal
    for (size_t t = T; t-- > 0;) {
        const float *state = &ctx->history_state[t * N];
        const float *previous_state = &ctx->history_state[(t - 1) * N];
        const float *input = &ctx->history_input[t * input_size];
        const float *pre_activation = &ctx->history_pre_activation[t * N];
        const float *dy = &output_gradient[t * output_size];
        memcpy(gx,&ctx->history_gradient[t*N],N);

        /*
         * 1. Gradient from readout to recurrent state.
         *
         * Only the state portion of readout_weights
         * contributes to the temporal gradient.
         */
        for (size_t i = 0; i < N; ++i) {
            float gradient = 0.0f;
            for (size_t o = 0; o < output_size; ++o) {
                gradient +=recurrent->readout_weights[o * F + input_size + i] * dy[o];
            }
            gx[i] += gradient;
        }

        /*
         * 2. Readout parameter gradients.
         *
         * readout_weights = [input | state]
         */
        for (size_t o = 0; o < output_size; ++o) {
            // Input contribution
            for (size_t i = 0; i < input_size; ++i) {
                ctx->gradient_readout_weights[o * input_size + i] += dy[o] * input[i];
            }
            size_t recurrent_start = input_size * output_size;
            // Recurrent state contribution
            for (size_t i = 0; i < N; ++i) {
                ctx->gradient_readout_weights[recurrent_start + o*N + i] += dy[o] * state[i];
            }
        }

        /*
         * 3. Activation gradient.
         *
         * delta = alpha * gx * f'(a)
         */
        for (size_t i = 0; i < N; ++i) {
            delta[i] = alpha * gx[i] * recurrent->activation.derivative(pre_activation[i]);
        }
        /*
         * 4. Input weights and recurrent bias gradients.
         */
        for (size_t i = 0; i < N; ++i) {
            ctx->gradient_bias[i] += delta[i];
            for (size_t j = 0; j < input_size; ++j) {
                ctx->gradient_input_weights[i * input_size + j] += delta[i] * input[j];
            }
        }

        /*
         * 5. Sparse recurrent weight gradients.
         *
         * Each connection k:
         * source      = connexion[k]
         * destination = i
         */
        for (size_t i = 0; i < N; ++i) {
            for (size_t k = recurrent->connexion_start[i];
                 k < recurrent->connexion_start[i + 1]; ++k) {
                const size_t j = recurrent->connexion[k];
                ctx->gradient_weights[k] += delta[i] * previous_state[j];
            }
        }

        /*
         * 6. Propagate gradient to previous timestep.
         *
         * gx_previous[j] =
         *     (1-alpha) * gx[j]
         *     + sum_i(Wrec[i,j] * delta[i])
         */
        if (t > 0) {

            float *previous_gradient = &ctx->history_gradient[(t - 1) * N];

            // Direct contribution from the leaky connection
            for (size_t j = 0; j < N; ++j) {
                previous_gradient[j] += (1.0f - alpha) * gx[j];
            }

            // Sparse recurrent contribution
            for (size_t i = 0; i < N; ++i) {
                for (size_t k = recurrent->connexion_start[i];k < recurrent->connexion_start[i + 1]; ++k) {
                    const size_t j = recurrent->connexion[k];
                    previous_gradient[j] += recurrent->weights[k] * delta[i];
                }
            }
        }
    aligned_free(delta);
    aligned_free(gx);
    }
}


static void recurrent_forward(Layer_t layer, const float *input)
{
    if (!layer || !layer->impl || !input)
        return;

    LayerRecurrent *recurrent = layer->impl;

    const size_t n = recurrent->neuron_count;
    const size_t input_size = layer->input_size;
    const float alpha = recurrent->leak_rate;
    const float beta = 1.0f - alpha;

    for (size_t i = 0; i < n; ++i) {
        float acc = recurrent->bias[i];
        acc-= randf_uniform(-.05f,.05f);    //bruit pour éviter synchronisation des boucles

        /* Connexions récurrentes. */
        const size_t start = recurrent->connexion_start[i];
        const size_t end = recurrent->connexion_start[i + 1];

        for (size_t k = start; k < end; ++k) {
            const size_t source = recurrent->connexion[k];
            acc += recurrent->weights[k] * recurrent->state[source];
        }

        /* Connexions de l'entrée. */
        const float *input_weights = recurrent->input_weights + i * input_size;
        acc += dot_product(input_weights, input, input_size);
        recurrent->next_state[i] = recurrent->activation.activation(acc);
    }

#ifdef __AVX2__

    const vecf alpha_v = vec_set1(alpha);
    const vecf beta_v = vec_set1(beta);

    size_t i = 0;

    for (; i + VEC_WIDTH <= n; i += VEC_WIDTH) {
        vecf old_state = vec_load(recurrent->state + i);
        vecf new_state = vec_load(recurrent->next_state + i);
        vecf result = vec_add(vec_mul(beta_v, old_state),vec_mul(alpha_v, new_state));
        vec_store(recurrent->next_state + i, result);
    }

    for (; i < n; ++i) {
        recurrent->next_state[i] = beta * recurrent->state[i] + alpha * recurrent->next_state[i];
    }

#else

    for (size_t i = 0; i < n; ++i) {
        recurrent->next_state[i] = beta * recurrent->state[i] + alpha * recurrent->next_state[i];
    }

#endif

    float *tmp = recurrent->state;
    recurrent->state = recurrent->next_state;
    recurrent->next_state = tmp;
    if(layer->trainable) {
        RNN_ctx* ctx = recurrent->ctx;
        if(recurrent_reserve_history(recurrent)){
            memcpy(&ctx->history_state[n*ctx->history_size],recurrent->state,n * sizeof(float));
            ctx->history_size++;
        }else{
            fprintf(stderr,"Echec dans l'allocation de memoire pour l'histoire du recurrent\n");
        }
    }else{
        reservoir_ctx *ctx = recurrent->ctx;
        memcpy(ctx->feature_buffer,input,input_size * sizeof(float));
        memcpy(ctx->feature_buffer + input_size,recurrent->state,n* sizeof(float));
    }


//readout
#ifdef __AVX2__
    size_t readout_size = layer->output_size;
    size_t internal_start = input_size * readout_size;
    for (size_t j = 0; j < readout_size; ++j) {
        const float *input_weights = recurrent->readout_weights + j * input_size;
        const float *weights = recurrent->readout_weights +internal_start + j * n;
        float acc = dot_product(input_weights,input,input_size);
        acc += dot_product(weights,recurrent->state,n);

        recurrent->readout[j] = acc;
    }

#else

    size_t readout_size = layer->output_size;
    size_t internal_start = input_size * readout_size;
    for (size_t o = 0; o < readout_size; ++o) {
        const float *input_weights = recurrent->readout_weights + o * input_size;
        const float *weights = recurrent->readout_weights + internal_start + o * n;
        float acc = 0.0f;

        for(size_t j=0;j<input_size;++j) {
            acc += input_weights[j] * input[j];
        }

        for (size_t i = 0; i < n; ++i)
            acc += weights[i] * recurrent->state[i];
        }
        recurrent->readout[o] = acc;
    }

#endif

}

static void free_reservoir_ctx(LayerRecurrent* layer){
    if(!layer){return;}

    reservoir_ctx* reservoir = layer->ctx;

    aligned_free(reservoir->rls_P);
    aligned_free(reservoir->feature_buffer);
    aligned_free(reservoir->rls_gain);
    aligned_free(reservoir->rls_P_phi);

    free(reservoir);
}

static void free_RNN_ctx(LayerRecurrent* layer){
    if(!layer){return;}

    RNN_ctx* ctx = layer->ctx;

    aligned_free(ctx->history_input);
    aligned_free(ctx->pre_activation);
    aligned_free(ctx->history_state);
    aligned_free(ctx->history_pre_activation);
    aligned_free(ctx->history_gradient);
    aligned_free(ctx->gradient_weights);
    aligned_free(ctx->gradient_input_weights);
    aligned_free(ctx->gradient_readout_weights);
    aligned_free(ctx->gradient_bias);

    free(ctx);
}

static RNN_ctx* create_RNN(size_t input_size,size_t n,size_t connection_count,size_t readout_size,size_t input_weight_count){

    RNN_ctx* ctx = malloc(sizeof(*ctx));
    if(!ctx){
        fprintf(stderr,"Erreur d'allocation du contexte de récurrence\n");
        return NULL;
    }

    ctx->history_size = 0;
    ctx->history_capacity = INITIAL_HISTORY_CAPACITY;
    ctx->connection_count = connection_count;

    ctx->history_input = recurrent_aligned_alloc(input_size*INITIAL_HISTORY_CAPACITY,sizeof(float));
    ctx->pre_activation = recurrent_aligned_alloc(n, sizeof(float));
    ctx->history_state = recurrent_aligned_alloc(n*INITIAL_HISTORY_CAPACITY, sizeof(float));
    ctx->history_pre_activation = recurrent_aligned_alloc(n*INITIAL_HISTORY_CAPACITY, sizeof(float));
    ctx->history_gradient = recurrent_aligned_alloc(n*INITIAL_HISTORY_CAPACITY, sizeof(float));
    ctx->gradient_weights = recurrent_aligned_alloc(connection_count,sizeof(float));
    ctx->gradient_input_weights = recurrent_aligned_alloc(input_weight_count,sizeof(float));
    ctx->gradient_readout_weights = recurrent_aligned_alloc(readout_size*(n+input_size),sizeof(float));
    ctx->gradient_bias = recurrent_aligned_alloc(n, sizeof(float));
    if( !ctx->pre_activation ||
        !ctx->history_state ||
        !ctx->history_pre_activation ||
        !ctx->history_gradient ||
        !ctx->history_input ||
        !ctx->gradient_weights ||
        !ctx->gradient_input_weights ||
        !ctx->gradient_readout_weights ||
        !ctx->gradient_bias){
            aligned_free(ctx->pre_activation);
            aligned_free(ctx->history_state);
            aligned_free(ctx->history_pre_activation);
            aligned_free(ctx->history_gradient);
            aligned_free(ctx->history_input);
            aligned_free(ctx->gradient_weights);
            aligned_free(ctx->gradient_input_weights);
            aligned_free(ctx->gradient_readout_weights);
            aligned_free(ctx->gradient_bias);

            free(ctx);
            return NULL;
    }

    memset(ctx->pre_activation, 0, n * sizeof(float));
    memset(ctx->history_state, 0, n *INITIAL_HISTORY_CAPACITY* sizeof(float));
    memset(ctx->history_pre_activation, 0, n *INITIAL_HISTORY_CAPACITY* sizeof(float));
    memset(ctx->history_input, 0, input_size*INITIAL_HISTORY_CAPACITY* sizeof(float));
    memset(ctx->history_gradient, 0, n *INITIAL_HISTORY_CAPACITY* sizeof(float));
    memset(ctx->gradient_weights, 0, connection_count* sizeof(float));
    memset(ctx->gradient_bias, 0, n * sizeof(float));
    memset(ctx->gradient_input_weights, 0, input_weight_count* sizeof(float));
    memset(ctx->gradient_readout_weights, 0, readout_size*(n+input_size)* sizeof(float));

    return ctx;
}




static reservoir_ctx *create_reservoir_ctx(size_t input_size,size_t neuron_count) {
    const size_t feature_count = input_size + neuron_count;

    reservoir_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        return NULL;
    }

    size_t matrix_size;
    if (!checked_mul_size(feature_count, feature_count, &matrix_size)) {
        free(ctx);
        return NULL;
    }

    ctx->feature_buffer = recurrent_aligned_alloc(feature_count, sizeof(float));
    ctx->rls_P = recurrent_aligned_alloc(matrix_size, sizeof(float));
    ctx->rls_gain = recurrent_aligned_alloc(feature_count, sizeof(float));
    ctx->rls_P_phi = recurrent_aligned_alloc(feature_count, sizeof(float));

    if (!ctx->feature_buffer ||
        !ctx->rls_P ||
        !ctx->rls_gain ||
        !ctx->rls_P_phi) {
        free_reservoir_ctx(&(LayerRecurrent){.ctx = ctx});
        return NULL;
        }

    ctx->forgetting_factor = 1.0f;
    ctx->regularization = 1.0f;

    memset(ctx->feature_buffer, 0,feature_count * sizeof(float));
    memset(ctx->rls_gain, 0,feature_count * sizeof(float));
    memset(ctx->rls_P_phi, 0,feature_count * sizeof(float));

    /*
     * P₀ = I / regularization
     */
    memset(ctx->rls_P, 0, matrix_size * sizeof(float));
    const float initial_value = 1.0f / ctx->regularization;

    for (size_t i = 0; i < feature_count; ++i) {
        ctx->rls_P[i * feature_count + i] = initial_value;
    }

    return ctx;
}


Layer_t layer_create_recurrent(size_t input_size,
    size_t neuron_count,
    size_t readout_size,
    float leak_rate,
    ActivationFunction activation,
    float average_density,
    float spectral_radius,
    bool trainable) {
    const size_t n = neuron_count;

    Layer_t layer = calloc(1, sizeof(*layer));
    if (!layer){return NULL;}

    LayerRecurrent *recurrent = calloc(1, sizeof(*recurrent));

    if (!recurrent) {
        free(layer);
        return NULL;
    }

    recurrent->neuron_count = n;
    recurrent->leak_rate = leak_rate;
    recurrent->activation = activation;
    layer->type = RECURRENT;
    layer->impl = recurrent;
    layer->input_size = input_size;
    layer->output_size = readout_size;
    layer->trainable = trainable;
    layer->destroy = recurrent_destroy;
    layer->forward = recurrent_forward;
    layer->update = NULL;

    recurrent->connexion_start = recurrent_aligned_alloc(n + 1, sizeof(size_t));
    if (!recurrent->connexion_start){goto allocation_error;}

    float lambda = (float)n * average_density;
    if (lambda < 1.0f){lambda = 1.0f;}
    size_t connection_count = 0;
    for (size_t i = 0; i < n; ++i) {
        recurrent->connexion_start[i] = connection_count;
        const size_t degree = random_poisson_degree(lambda, n);

        if (!checked_add_size(connection_count, degree,&connection_count)) {
            goto allocation_error;
        }
    }

    recurrent->connexion_start[n] = connection_count;
    recurrent->connexion = recurrent_aligned_alloc(connection_count, sizeof(size_t));
    recurrent->weights = recurrent_aligned_alloc(connection_count, sizeof(float));
    recurrent->readout_weights = recurrent_aligned_alloc(readout_size*(n+input_size),sizeof(float));
    recurrent->bias = recurrent_aligned_alloc(neuron_count, sizeof(float));
    if (!recurrent->connexion || !recurrent->weights || !recurrent->readout_weights || !recurrent->bias){goto allocation_error;}

    for (size_t i = 0; i < connection_count; ++i) {
        recurrent->connexion[i] =(size_t)(rand() % n);
        recurrent->weights[i] = randf_uniform(-1.0f, 1.0f);
    }
    float limit = sqrtf(6.0f / (float)(readout_size*(n+input_size)));
    for(size_t i=0 ; i<readout_size*(n+input_size);++i){
        float r = (float)rand() / (float)RAND_MAX;
        recurrent->readout_weights[i] = (2.0f * r - 1.0f) * limit;
    }

    size_t input_weight_count;
    if (!checked_mul_size(n, input_size, &input_weight_count)){goto allocation_error;}

    recurrent->input_weights = recurrent_aligned_alloc(input_weight_count, sizeof(float));
    if (!recurrent->input_weights){goto allocation_error;}

    for (size_t i = 0; i < input_weight_count; ++i) {
        recurrent->input_weights[i] = randf_uniform(-1.0f, 1.0f);
    }

    recurrent->state = recurrent_aligned_alloc(n, sizeof(float));
    recurrent->next_state = recurrent_aligned_alloc(n, sizeof(float));
    recurrent->readout = recurrent_aligned_alloc(readout_size, sizeof(float));
    if (!recurrent->state || !recurrent->next_state || !recurrent->readout){goto allocation_error;}
    memset(recurrent->state, 0, n * sizeof(float));
    memset(recurrent->next_state, 0, n * sizeof(float));
    memset(recurrent->readout, 0, readout_size * sizeof(float));
    const float rho = spectral_radius_estimate(recurrent, SPECTRAL_RADIUS_ITERATION);
    if (!isfinite(rho)){goto allocation_error;}
    if (rho > 1e-12f) {
        const float scale = spectral_radius / rho;
        for (size_t i = 0; i < connection_count; ++i) {
            recurrent->weights[i] *= scale;
        }
    }

    if(layer->trainable){
        recurrent->ctx = create_RNN(input_size,n,connection_count,readout_size,input_weight_count);
        if(!recurrent->ctx){goto allocation_error;}
        layer->backward = rnn_backward;
        recurrent->free_ctx = free_RNN_ctx;
    }else{
        recurrent->ctx = create_reservoir_ctx(input_size,n);
        if(!recurrent->ctx){goto allocation_error;}
        layer->backward = backward_layer_reservoir_rls;
        recurrent->free_ctx = free_reservoir_ctx;
    }
    if(!recurrent->ctx){goto allocation_error;}

    return layer;

allocation_error:
    fprintf(stderr, "Erreur lors de la création du layer recurrent\n");
    recurrent_destroy(layer);
    return NULL;
}
