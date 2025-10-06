#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include "rna.h"


pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;


/*** Fonction d'activation sigmoide ***/
double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}


/*** Fonction pour générer un nombre aléatoire ***/
double random_value(void) {
    return ((double)rand() / RAND_MAX) * 2 - 1;
}



/***  Initialisation des poids et biais ***/
void  initiatisation_rna(RNA *rna) {

    // Poids entre la couche d'entrée à couche cachée
    for (int i = 0; i < INPUT_NEURONS; i++) {
        for (int j = 0; j < HIDDEN_NEURONS; j++) {
                rna->poids_ce_cc[i][j] = random_value();
        }
    }

    // Biais de la couche cachée
    for (int j = 0; j < HIDDEN_NEURONS; j++) {
        rna->Biais_cc[j] = random_value();
    }

    // Poids entre la couche cachée à couche de sortie
    for (int j = 0; j < HIDDEN_NEURONS; j++) {
        for (int k = 0; k < OUTPUT_NEURONS; k++) {
            rna->poids_cc_cs[j][k] = random_value();
        }
    }

    // Biais de la couche de sortie
    rna->Biais_cs[0] = random_value();

}


/*** Propagation avant ***/
void propagation_avant(RNA *rna, double entree[INPUT_NEURONS], double Z[HIDDEN_NEURONS],
     double sortie[OUTPUT_NEURONS]) {

    // Calcul des activations de la couche cachée
    for (int j = 0; j < HIDDEN_NEURONS; j++) {
        Z[j] = 0;
        for (int i = 0; i < INPUT_NEURONS; i++) {
            Z[j] += entree[i] * rna->poids_ce_cc[i][j];
        }
        Z[j] += rna->Biais_cc[j];
        Z[j] = sigmoid(Z[j]);
    }

    // Calcul des activations de la couche de sortie
    for (int k = 0; k < OUTPUT_NEURONS; k++) {
        sortie[k] = 0;
        for (int j = 0; j < HIDDEN_NEURONS; j++) {
            sortie[k] += Z[j] * rna->poids_cc_cs[j][k];
        }
        sortie[k] += rna->Biais_cs[k];
        sortie[k] = sigmoid(sortie[k]);
    }
}



/*** Fonction de rétropropagation (backpropagation) ***/
void retropropagation(RNA *rna, double entree[INPUT_NEURONS], double Z[HIDDEN_NEURONS],
     double sortie[OUTPUT_NEURONS], double cible[OUTPUT_NEURONS], double taux_apprentissage) {


    // Calcul des erreurs de la couche de sortie
    double erreur_cs[OUTPUT_NEURONS];
    for (int k = 0; k < OUTPUT_NEURONS; k++) {
        erreur_cs[k] = (cible[k] - sortie[k]) * sortie[k] * (1 - sortie[k]);
    }

    // Rétropropagation de l’erreur vers la couche cachée
    double erreur_cc[HIDDEN_NEURONS] = {0};
    for (int j = 0; j < HIDDEN_NEURONS; j++) {
        for (int k = 0; k < OUTPUT_NEURONS; k++) {
            erreur_cc[j] += erreur_cs[k] * rna->poids_cc_cs[j][k];
        }
        erreur_cc[j] *= Z[j] * (1 - Z[j]);

    }
    // Mise à jour des poids et biais de la couche de sortie
    for (int k = 0; k < OUTPUT_NEURONS; k++) {
        rna->Biais_cs[k] += taux_apprentissage * erreur_cs[k];
        for (int j = 0; j < HIDDEN_NEURONS; j++) {
            rna->poids_cc_cs[j][k] += taux_apprentissage * erreur_cs[k] * Z[j];
        }
    }
    // Mise à jour des poids et biais de la couche cachée
    for (int j = 0; j < HIDDEN_NEURONS; j++) {
        rna->Biais_cc[j] += taux_apprentissage * erreur_cc[j];
        for (int i = 0; i < INPUT_NEURONS; i++) {
            rna->poids_ce_cc[i][j] += taux_apprentissage * erreur_cc[j] * entree[i];
        }
    }
}



/*** Fonction de entraînement du réseau ***/
void entrainement(RNA *rna, double entree[INPUT_NEURONS], double cible[OUTPUT_NEURONS], 
    double taux_apprentissage) {

    double Z[HIDDEN_NEURONS];
    double sortie[OUTPUT_NEURONS];
 
    propagation_avant(rna, entree, Z, sortie);
    retropropagation(rna, entree, Z, sortie, cible, taux_apprentissage);
}



/*** Calcule MSE (Mean Squared Error) ***/
double calcul_mse(RNA *rna, JeuDonnees *data) {
    double mse = 0.0;
    double Z[HIDDEN_NEURONS];
    double sortie[OUTPUT_NEURONS];

    for (int i = 0; i < 4; i++) {
        propagation_avant(rna, data->input[i], Z, sortie);
        for (int k = 0; k < OUTPUT_NEURONS; k++) {
            mse += pow(data->target[i][k] - sortie[k], 2);
        }
    }
    return mse / 4;
}



/*** Fonction thread pour l'entraînement ***/
void* thread_entrainement(void* arg) {
    Tache* tache = (Tache*)arg;
    RNA* rna = tache->rna;
    JeuDonnees* data = tache->data;
    int thread_id = tache->thread_id;

    // Entraînement du réseau sur le jeu de données
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        for (int i = 0; i < 4; i++) {
            entrainement(rna, data->input[i], data->target[i], TAUX_APPRENTISSAGE);
        }
    }

    // Affichage protégé par mutex
    pthread_mutex_lock(&mutex);
    printf("Thread %d a terminé l'entraînement sur le jeu de données %s\n", thread_id, data->nom);
    pthread_mutex_unlock(&mutex);
    return NULL;
}



/*** Fonction affichage les résultats avec mutex ***/
void affichage_resultats(RNA* rna, JeuDonnees* data) {
    pthread_mutex_lock(&mutex);
    printf("Résultats pour le jeu de données %s:\n", data->nom);
    for (int i = 0; i < 4; i++) {
        double output[OUTPUT_NEURONS];
        double tempZ[HIDDEN_NEURONS];
        propagation_avant(rna, data->input[i], tempZ, output);
        printf("Input: %.0f, %.0f => Output: %.4f (Cible: %.0f)\n",
         data->input[i][0], data->input[i][1], output[0], data->target[i][0]);
    }
    pthread_mutex_unlock(&mutex);
}