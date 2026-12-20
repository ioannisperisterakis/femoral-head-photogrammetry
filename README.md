# Τρισδιάστατη ανακατασκευή μηριαίας κεφαλής μέσω φωτογραμμετρίας — κώδικας

Κώδικας της διπλωματικής εργασίας «Τρισδιάστατη Ανακατασκευή Μηριαίας Κεφαλής μέσω Φωτογραμμετρίας»,
Ιωάννης Περιστεράκης, Τμήμα Ηλεκτρολόγων και Ηλεκτρονικών Μηχανικών, Πανεπιστήμιο Δυτικής Αττικής, 2026.
Επιβλέπων: Ηλίας Σταύρακας, Καθηγητής.

Δύο δείγματα μηριαίας κεφαλής (st5, st3) φωτογραφήθηκαν με κινητό τηλέφωνο σε δύο προσανατολισμούς,
κατατμήθηκαν με το SAM 2, ανακατασκευάστηκαν με ενιαία επίλυση στο Meshroom και συγκρίθηκαν με
πλέγματα σαρωτή μπλε λέιζερ, με κλίμακα από ψηφιακό παχύμετρο.

Ο κώδικας γράφτηκε με το εργαλείο τεχνητής νοημοσύνης Claude (Anthropic), όπως δηλώνεται στο Παράρτημα Α της εργασίας.
Ορισμένα scripts των φακέλων 5, 7 και 8 γράφτηκαν ξανά μετά την αρχική ανάλυση, επειδή ο αρχικός κώδικας δεν διατηρήθηκε·
αναπαράγουν τις τιμές των πινάκων της εργασίας. Ποιο script δίνει κάθε πίνακα, και τι έδειξε ο έλεγχος, γράφεται στο
[`9_elegxos_pinakon/PIGES_ARITHMON.md`](9_elegxos_pinakon/PIGES_ARITHMON.md).

## Οργάνωση (Πίνακας 3.7 της εργασίας)

| Φάκελος | Περιεχόμενο | Κύρια αρχεία | Ενότητα |
|---|---|---|---|
| `1_proepexergasia` | Κατάτμηση, περικοπή, μεταδεδομένα | `sam2_masks_st3.py`, `crop_scale_st3.py` | 3.5 |
| `2_vathmonomisi_kameras` | Βελτιστοποίηση δεσμών χωρίς όρια | `load.py`, `ba.py`, `lm.py` | 4.4.2 |
| `3_hausdorff_opes` | Απόσταση Hausdorff, οπές της αναφοράς | `h2.py`, `h3.py` | 4.8 |
| `4_epalitheusi` | Έλεγχος από τους πίνακες 4 × 4 | `verify.py`, `verify_icp.py` | Παρ. Β |
| `5_analysi_sygkrisis` | Κλίμακα, ευθυγράμμιση, μετρικές, σάρωση κλίμακας | `analysi_sygkrisis.py` | 3.8–3.10, 4.5–4.8 |
| `6_katharismos_kai_rachi` | Καθαρισμός πλέγματος, μέγιστο πλάτος | `clean_st3.py`, `width.py` | 3.7, 4.4.3, 4.5 |
| `7_tomeas_kai_pca` | Αζιμουθιακός τομέας, κύριοι άξονες | `analysi_tomea_pca.py` | 4.7, 4.9.2 |
| `8_eikones` | Σύγκλιση του ICP, εικόνες | `aftiries_st3.py`, `sygklisi_st5.py` | 4.6 |
| `9_elegxos_pinakon` | Προέλευση κάθε αριθμού των πινάκων | `elegxos_pinakon.py`, `PIGES_ARITHMON.md` | — |

Τα αρχεία `*_log.txt`, `*.log` και `*.json` είναι οι έξοδοι των εκτελέσεων που έδωσαν τις τιμές της εργασίας.
Οι πίνακες μετασχηματισμού του Παραρτήματος Β είναι στο `4_epalitheusi/` (`st5_transform_4x4.txt`, `st3_transform_4x4.txt`).

## Αποσπάσματα του Παραρτήματος Γ

Οι αριθμοί γραμμών των αποσπασμάτων του Παραρτήματος Γ αντιστοιχούν στα αρχεία αυτού του αποθετηρίου.

| Απόσπασμα | Αρχείο | Γραμμές |
|---|---|---|
| Γ.1 | `1_proepexergasia/sam2_masks_st3.py` | 120–125 |
| Γ.2 | `1_proepexergasia/sam2_masks_st3.py` | 146–153 |
| Γ.3 | `1_proepexergasia/sam2_masks_st3.py` | 312–340 |
| Γ.4 | `1_proepexergasia/crop_scale_st3.py` | 112–122 |
| Γ.5 | `1_proepexergasia/crop_scale_st3.py` | 131–156 |
| Γ.6 | `1_proepexergasia/crop_scale_st3.py` | 198–209 |
| Γ.7 | `2_vathmonomisi_kameras/lm.py` | 19–28 |
| Γ.8 | `2_vathmonomisi_kameras/lm.py` | 76–91 |
| Γ.9 | `5_analysi_sygkrisis/analysi_sygkrisis.py` | 65–78 |
| Γ.10 | `5_analysi_sygkrisis/analysi_sygkrisis.py` | 105–122 |
| Γ.11 | `5_analysi_sygkrisis/analysi_sygkrisis.py` | 183–190 |
| Γ.12 | `5_analysi_sygkrisis/analysi_sygkrisis.py` | 354–371 |
| Γ.13 | `6_katharismos_kai_rachi/width.py` | 12–36 |

## Εγκατάσταση

```
pip install -r requirements.txt
```

Python 3.10 ή νεότερη. Το `lm.py` θέλει επιπλέον JAX. Οι μάσκες του φακέλου 1 θέλουν PyTorch και το
[SAM 2](https://github.com/facebookresearch/sam2), και έτρεξαν σε υπολογιστή με κάρτα γραφικών NVIDIA (Πίνακας 3.2).
Το `2_vathmonomisi_kameras/dump.cpp` διαβάζει το `sfm.abc` του Meshroom και θέλει τη βιβλιοθήκη Alembic.

## Δεδομένα

Οι φωτογραφίες, τα πλέγματα (`.obj`) και τα έργα Meshroom δεν περιλαμβάνονται, λόγω μεγέθους.
Τα scripts περιμένουν:
- τα φωτογραμμετρικά πλέγματα (`st5_photogrammetry_clean.obj`, `st3_photogrammetry_clean.obj`, σε μονάδες Meshroom),
- τα πλέγματα του σαρωτή (`st5.obj`, `st3.obj`, σε mm),
- τα `cameras.sfm` του StructureFromMotion, όπου χρειάζονται.

Κλίμακες από το παχύμετρο: st5 151,4763 και st3 178,1477 mm ανά μονάδα Meshroom (Ενότητα 4.5).

Διαδρομές: τα scripts του φακέλου 1 έχουν τις διαδρομές του υπολογιστή όπου έτρεξαν (`D:\...`), και τα scripts των
φακέλων 2, 3 και 4 τις διαδρομές του περιβάλλοντος όπου έτρεξαν (`/mnt/user-data/...`). Για να τρέξουν αλλού, οι
διαδρομές στην αρχή κάθε αρχείου αλλάζουν στους φακέλους των δεδομένων. Τα υπόλοιπα παίρνουν τα αρχεία ως ορίσματα.

## Εκτέλεση

Κύρια ανάλυση (κλίμακα, ευθυγράμμιση, μετρικές, σάρωση κλίμακας):
```
cd 5_analysi_sygkrisis
python analysi_sygkrisis.py --name st5 --photo st5_photogrammetry_clean.obj --ref st5.obj --caliper 60.83 --init pca --compare ../4_epalitheusi/st5_transform_4x4.txt
python analysi_sygkrisis.py --name st3 --photo st3_photogrammetry_clean.obj --ref st3.obj --caliper 62.05 --init random --compare ../4_epalitheusi/st3_transform_4x4.txt
```

Μέγιστο πλάτος και τοπικές κορυφές (Πίνακας 4.10):
```
python 6_katharismos_kai_rachi/width.py st3_photogrammetry_clean.obj st3.obj
```

Τομέας και κύριοι άξονες (Πίνακες 4.15, 4.23):
```
python 7_tomeas_kai_pca/analysi_tomea_pca.py --st5-photo st5_photogrammetry_clean.obj --st5-ref st5.obj --st5-T 4_epalitheusi/st5_transform_4x4.txt --st5-sfm cameras.sfm --st3-photo st3_photogrammetry_clean.obj --st3-ref st3.obj --st3-T 4_epalitheusi/st3_transform_4x4.txt
```

Σύγκλιση του ICP (Πίνακες 4.11, 4.12):
```
python 8_eikones/aftiries_st3.py st3_photogrammetry_clean.obj st3.obj 4_epalitheusi/st3_transform_4x4.txt
python 8_eikones/sygklisi_st5.py st5_photogrammetry_clean.obj st5.obj
```

Όπου το αποτέλεσμα εξαρτάται από τυχαίες αρχικές θέσεις (200 αφετηρίες, έλεγχος μοναδικότητας), ο κώδικας χρησιμοποιεί
σταθερό σπόρο, ώστε κάθε εκτέλεση να δίνει τις ίδιες τιμές.

## Εικόνες

| Εικόνα | Αρχείο | Script |
|---|---|---|
| 3.1 | `workflow.png` | `wf.py` |
| 4.4 | `st5_masks.png` | `fig_maskes_st5.py` |
| 4.8, 4.9 | `st5_shaded.png`, `st3_shaded.png` | `prep_data.py` → `shade.py` |
| 4.10 | `22_st3_multistart.png` | `aftiries_st3.py` → `fig_aftiries.py` |
| 4.11 | `e03_v1_v2_maps.jpg` | `prep_data.py` → `_f17.py` → `fig_v1_v2.py` |
| 4.12 | `20_icp_landscape.png` | `prep_data.py` → `fig_avlaki_icp.py` |
| 4.13 | `17_deviation_final.png` | `prep_data.py` → `_f17.py` |
| 4.14 | `18_scale_convergence.png` | `fig_sarosi_klimakas.py` (από τα αποτελέσματα του φακέλου 5) |
| 4.15 | `19_st3_deviation.png` | `prep_data.py` → `_f19.py` |
| 4.16 | `21_st3_scale_sweep.png` | `fig_sarosi_klimakas.py` |

Τα scripts είναι στον φάκελο `8_eikones` και οι εικόνες που παρήγαγαν στο `8_eikones/paragomena`.
Οι συνθέσεις φωτογραφιών του Κεφαλαίου 3 φτιάχνονται με το `composites.py`· οι ίδιες οι φωτογραφίες δεν περιλαμβάνονται.
