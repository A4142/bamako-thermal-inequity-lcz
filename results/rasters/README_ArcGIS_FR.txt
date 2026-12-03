CARTES SVI / TSI / CHVI ET LCZ POUR ARCGIS PRO
==============================================
Projection : WGS 84 / UTM zone 29N (EPSG:32629). Lignes ordonnées nord -> sud (orientation correcte).
Produites par scripts/10_lcz_common_grid_filter_transitions.py et scripts/11_svi_tsi_chvi_surfaces.py.

1. Fichiers
-----------
Indices interpolés (float32, NoData = -9999, cellule 100 m, 500 m buffers) :
  SVI_2018_500m_interp.tif   SVI_2024_500m_interp.tif    Éq. 1 : SVI = [(1 - Wealth_norm) + Age_norm + Housing_norm] / 3
  TSI_2018_500m_interp.tif   TSI_2024_500m_interp.tif    Éq. 3 : TSI = minmax(LST_norm + NDBI_norm - NDVI_norm)
  CHVI_2018_500m_interp.tif  CHVI_2024_500m_interp.tif   Éq. 4 : CHVI = (SVI + TSI) / 2
CHVI classé (uint8, NoData = 0), comme la Fig. A.3 (c, d) :
  CHVI_2018_500m_classes.tif, CHVI_2024_500m_classes.tif
  1 = < 0 (dépassement d'interpolation), 2 = 0,0–0,1, 3 = 0,1–0,2, 4 = 0,2–0,3, 5 = 0,3–0,4,
  6 = 0,4–0,5, 7 = 0,5–0,6, 8 = 0,6–0,7, 9 = > 0,7
Masque d'extrapolation (uint8, NoData = 255) :
  Extrapolation_mask_2018.tif, Extrapolation_mask_2024.tif
  1 = hors de l'enveloppe convexe des clusters DHS (remplissage plus-proche-voisin) ; 0 = à l'intérieur
Cartes LCZ finales (30 m, uint8, couleurs WUDAPT intégrées, NoData = 0) :
  Bamako_LCZ_2014/2018/2024_final_r5_bclean_commongrid.tif
  Codes : 1 LCZ 3 | 2 LCZ 3_7 | 3 LCZ 5 | 4 LCZ 5_6 | 5 LCZ 6 | 6 LCZ 7 | 7 LCZ 9 | 8 LCZ 10 |
          9 LCZ A | 10 LCZ B | 11 LCZ C | 12 LCZ D | 13 LCZ E | 14 LCZ F | 15 LCZ G
Surface_ranges.csv : plage des clusters, plage des surfaces, % de dépassement et % extrapolé.

2. Reproduire la Fig. 16 (2024) dans ArcGIS Pro
------------------------------------------------
a) Ajouter Bamako_LCZ_2024_final_r5_bclean_commongrid.tif : la table de couleurs est lue
   automatiquement (Symbologie > Valeurs uniques, ou Colormap).
b) Ajouter CHVI_2024_500m_interp.tif et SVI_2024_500m_interp.tif :
   Symbologie > Étirer (Stretch), type Minimum–Maximum, palette jaune–orange–rouge
   (plus élevé = plus vulnérable). Statistiques : CHVI 0,10–0,89 ; SVI –0,11–1,21.
   Plages observées aux clusters (à indiquer en légende) : CHVI 0,20–0,79 ; SVI 0,06–0,88.
   Les valeurs hors de ces plages sont des dépassements d'interpolation (pas des valeurs d'indice).
c) Ajouter Extrapolation_mask_2024.tif au-dessus : Symbologie > Valeurs uniques ;
   valeur 0 = sans couleur ; valeur 1 = remplissage hachuré (ou gris 40 % de transparence).
   Libellé : « Extrapolation hors de l'enveloppe des clusters (45 % de la surface) ».
d) Ajouter les limites communales (mli_admbnda_adm3_1m_gov_20211110b.shp), contour gris 0,5 pt.
e) Encadrés de formules : reprendre exactement les Éq. 1, 3 et 4 ci-dessus.

3. Reproduire la Fig. A.3 (c, d)
--------------------------------
CHVI_2018_500m_classes.tif et CHVI_2024_500m_classes.tif : Symbologie > Valeurs uniques,
couleurs bleu (classe 1) -> rouge (classe 9) ; ajouter le masque d'extrapolation de chaque année.

4. Important
------------
- Surfaces de visualisation seulement : tous les résultats chiffrés viennent des valeurs aux clusters.
- Les anciens GeoTIFF (CHVI_500m_Raster_2018/2024.tif, SVI_500m_Raster_Map_2024.tif) avaient
  leurs lignes inversées (nord–sud) par rapport à leur géoréférencement : ne plus les utiliser.
- Les coordonnées des clusters DHS ne sont pas incluses (conditions d'utilisation DHS).
