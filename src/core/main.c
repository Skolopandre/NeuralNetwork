#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <windows.h>
#include "Training.h"
#include "tests.h"

/*
 *Exemples d'utilisations du framework
 *L'ensemble de ces exemples sont dispos dans tests.c/h
 *et servent, à la fois de démonstration, mais également
 *de mesure des performances des réseaux.
 *
 *Pour tester MNIST, veuillez d'abord télécharger le jeu de donnée
 *et renseigner en argument les emplacements des fichiers.
 *Le dataloader fait le reste.
 *
 *Le reservoir est expérimental mais fonctionnel. Pour toute information,
 *une documentation sera réalisée quand j'aurai le temps
 *
 *Recurrent fully-trainable passe encore quelques tests.
 *Celui-ci produit encore des segfaults, je ne recommande donc pas de le
 *tester actuellement
 */


int main(){
    SetConsoleOutputCP(CP_UTF8);
#ifdef __AVX2__
    printf("AVX2 enabled\n");
#else
    printf("Scalar version\n");
#endif
    srand(time(NULL));

    int choix;


    printf("Que souhaitez-vous faire? \n"
           "(1) - benchmark speed\n"
           "(2) - Tester XOR\n"
           "(3) - MNIST\n"
           "(4) - test reservoir\n"
           "(5) - test recurrent fully-trainable\n");
    scanf("%d",&choix);
    switch(choix) {
        case 1:
            benchmark();
            break;
        case 2:
            XOR();
            break;
        case 3:
            MNIST("data/train-images.idx3-ubyte",   //datafile
                "data/train-labels.idx1-ubyte",     //labelfile
                "data/t10k-images.idx3-ubyte",  //data test file
                "data/t10k-labels.idx1-ubyte"); //label test file
            break;
        case 4 :
            reservoirTest();
            break;
        case 5 :
            recurrentTest();
            break;
    }

    return 0;
}
