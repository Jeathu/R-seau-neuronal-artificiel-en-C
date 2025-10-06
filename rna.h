#ifndef RNA_H
#define RNA_H

#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <math.h>
#include <time.h>
#include <unistd.h>


#define INPUT_NEURONS 2
#define HIDDEN_NEURONS 3
#define OUTPUT_NEURONS 1
#define EPOCHS 10000
#define TAUX_APPRENTISSAGE 0.5


extern pthread_mutex_t mutex;


// Structure pour le réseau de neurones
typedef struct {
     double  poids_ce_cc[INPUT_NEURONS][HIDDEN_NEURONS]; // poids couche d'entrée et couche cachée
     double  Biais_cc[HIDDEN_NEURONS];    // biais de la couche cachée
     double  poids_cc_cs[HIDDEN_NEURONS][OUTPUT_NEURONS];    // poids couche cachée et couche de sortie
     double  Biais_cs[OUTPUT_NEURONS];    // biais de la couche de sortie
}RNA;


// Structure pour les jeux de données
typedef struct {
     const char *nom;
     double input[4][INPUT_NEURONS];
     double target[4][OUTPUT_NEURONS];
} JeuDonnees;


// Structure pour les taches des threads
typedef struct {
    RNA *rna;
    JeuDonnees *data;
    int thread_id;
} Tache;




double sigmoid(double x);
double random_value(void);
void  initiatisation_rna(RNA *rna);

void propagation_avant(RNA *rna, double entree[INPUT_NEURONS], 
double Z[HIDDEN_NEURONS], double sortie[OUTPUT_NEURONS]);


void retropropagation(RNA *rna, double entree[INPUT_NEURONS], double Z[HIDDEN_NEURONS],
double sortie[OUTPUT_NEURONS], double cible[OUTPUT_NEURONS], double taux_apprentissage);


void entrainement(RNA *rna, double entree[INPUT_NEURONS], 
double cible[OUTPUT_NEURONS], double taux_apprentissage); 

double calcul_mse(RNA *rna, JeuDonnees *data);

void* thread_entrainement(void* arg);
void affichage_resultats(RNA* rna, JeuDonnees* data);


#endif // RNA_H