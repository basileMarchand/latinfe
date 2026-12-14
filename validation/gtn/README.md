# Vérification GTN du cylindre entaillé M0 avec code_aster

Deux implémentations indépendantes du même problème discret : d'un côté
code_aster dans l’image Simvia 18.1.0 avec un comportement MFront indépendant, de
l'autre les trajectoires archivées du prototype (Newton de référence et LATIN
W1–AA(5)). Ce n'est pas un comparatif de temps, ni une validation physique
du matériau ou de la localisation.

## Mise en données

- 1 152 HEXA8 en petites déformations, 9 216 points de Gauss, cylindre M0
  du manuscrit. La géométrie et les poids d'origine sont dans
  reference_mesh.npz ; prepare.py construit le .mail et les chargements
  à partir des 48 instants archivés (pas de 0,1 s).
- Traction–torsion déphasées : déplacement axial maximal 0,52 mm et amplitude
  de torsion 0,055 rad. Les relations linéaires aux deux mors bloquent la
  composante circonférentielle, mais pas la composante radiale. Les noeuds
  situés sur l'axe aux extrémités ont leurs deux composantes transverses fixées.
  Le couple est recomposé par la somme y*Fz - z*Fy sur le mors chargé.
- GTN associé local : élasticité linéaire et écrouissage matriciel linéaire,
  nucléation gaussienne, croissance et coalescence. MFront intègre les
  équations couplées par Euler arrière sur le tenseur élastique complet
  (six composantes), le multiplicateur, la déformation plastique matricielle
  et la porosité. Le prédicteur est élastique et le Jacobien local utilise des
  différences centrées. L'état stocke f−f0, avec f0=0,018. On n'utilise ni le
  GTN natif en grandes déformations, ni le retour JAX réduit aux invariants.
- La recherche linéaire globale ne change pas la grille des incréments
  physiques. Les alarmes MFront en mode prototype et TEMP non prescrit sont
  documentées : la loi est isotherme, à coefficients constants, et n'est pas
  qualifiée pour les études de sûreté.

## Reproduire et vérifier

Depuis la racine du dépôt, suivre le README principal pour relancer le cas
Python puis le contrôle code_aster dans l’image Simvia. La loi MFront est
compilée dans cette même image. Les coordonnées, les poids et la grille
temporelle sont vérifiés avant de comparer force, couple, déformation
interne à l’entaille et porosité, y compris au-delà du seuil de coalescence.
