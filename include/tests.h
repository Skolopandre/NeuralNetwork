#ifndef TESTS_H
#define TESTS_H

void benchmark();

void XOR();

void MNIST(
    char* data_file,
    char* label_file,
    char* test_data_file,
    char* test_labels_file
    );

void reservoirTest();

void recurrentTest();

#endif //TESTS_H
