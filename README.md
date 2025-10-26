# 🧠 Réseau de Neurones Artificiels en C

**Auteur :** KUGATHAS Jeathusan  
**Formation :** Master 1 Informatique et Big Data (M1 IBD)  
**Projet :** Implémentation d’un réseau de neurones artificiels simple en langage C  

---

## 🎯 Objectif du projet

Ce projet a pour but de créer en **C** un petit **réseau de neurones artificiels** capable d’apprendre à reproduire le comportement de **portes logiques** :  
- AND  
- OR  
- XOR  

L’apprentissage est basé sur la **descente de gradient** et la **rétropropagation de l’erreur**, avec la **Mean Squared Error (MSE)** comme fonction de perte.  
Des **threads** sont utilisés pour entraîner plusieurs réseaux en parallèle, chacun dédié à une porte logique.

---

## 🧩 Architecture du réseau

Le modèle comprend :
- 2 **neurones d’entrée**  
- 3 **neurones cachés**  
- 1 **neurone de sortie**

Le réseau utilise une **fonction d’activation sigmoïde** pour introduire de la non-linéarité.  
Les **poids et biais** sont initialisés aléatoirement afin d’assurer une bonne diversité et une convergence plus rapide.


---

## ⚙️ Étapes d’implémentation

1. **Initialisation** : génération aléatoire des poids et biais.  
2. **Propagation avant** : calcul des sorties du réseau à partir des entrées.  
3. **Calcul de l’erreur (MSE)** : comparaison entre les sorties prédites et les valeurs attendues.  
4. **Rétropropagation** : ajustement des poids et biais en fonction de l’erreur.  
5. **Apprentissage multi-thread** : entraînement simultané de trois réseaux (AND, OR, XOR) sur plusieurs cœurs.

---

## 📊 Résultats obtenus

- À **100 époques**, le réseau ne converge pas correctement (erreurs encore importantes).  
- À **10 000 époques**, le réseau apprend parfaitement les trois portes logiques.  

Ce résultat montre l’importance du nombre d’itérations pour obtenir une bonne précision.

---

## 🧵 Gestion du parallélisme

Trois **threads** indépendants sont utilisés :
- Un pour la porte AND  
- Un pour la porte OR  
- Un pour la porte XOR  

Chaque thread entraîne son propre réseau.  
Les affichages sont synchronisés à l’aide d’un **mutex** pour éviter les conflits de texte dans la console.

---

## 💻 Compilation et exécution

### Compilation :
```bash
gcc -pthread -o neural_network main.c

./main.c
