#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include "rna.h"



int main() {

    srand(time(NULL));

    /*** Jeu de données ***/
    JeuDonnees logique_AND = {
        .nom = "Logique AND",
        .input = { 
            {0, 0},
            {0, 1}, 
            {1, 0}, 
            {1, 1} 
        },
        .target = { {0}, {0}, {0}, {1} }
    };

    JeuDonnees logique_OR = {
        .nom = "Logique OR",
        .input = { 
            {0, 0},
            {0, 1},
            {1, 0},
            {1, 1}
        },
        .target = { {0}, {1}, {1}, {1} }
    };


    JeuDonnees logique_XOR = {
        .nom = "Logique XOR",
        .input = { 
            {0, 0}, 
            {0, 1}, 
            {1, 0}, 
            {1, 1} 
        },
        .target = { {0}, {1}, {1}, {0} }
    };


    RNA rna_and, rna_or, rna_xor;
    initiatisation_rna(&rna_and);
    initiatisation_rna(&rna_or);
    initiatisation_rna(&rna_xor);


    // Préparation des tâches pour les threads
    Tache taches[3] = {
        { .rna = &rna_and, .data = &logique_AND, .thread_id = 1 },
        { .rna = &rna_or, .data = &logique_OR, .thread_id = 2 },
        { .rna = &rna_xor, .data = &logique_XOR, .thread_id = 3 }
    };


    // Création des threads
    pthread_t threads[3];
    for (int i = 0; i < 3; i++) {
        pthread_create(&threads[i], NULL, thread_entrainement, (void*)&taches[i]);
    }


    // Attente de la fin des threads
    for (int i = 0; i < 3; i++) {
        pthread_join(threads[i], NULL);
    }


    pthread_mutex_lock(&mutex);
    printf("\nErreurs finales (MSE) :\n");
    printf("%s: MSE = %.6f\n", logique_AND.nom, calcul_mse(&rna_and, &logique_AND));
    printf("%s: MSE = %.6f\n", logique_OR.nom, calcul_mse(&rna_or, &logique_OR));
    printf("%s: MSE = %.6f\n", logique_XOR.nom, calcul_mse(&rna_xor, &logique_XOR));
    pthread_mutex_unlock(&mutex);

    printf("\nRésultats après entraînement :\n");
    affichage_resultats(&rna_and, &logique_AND);
    affichage_resultats(&rna_or, &logique_OR);
    affichage_resultats(&rna_xor, &logique_XOR);


    pthread_mutex_destroy(&mutex);

    return 0;

}


// gcc -Wall -o rna rna.c main.c -lm -lpthread
// ./rna
