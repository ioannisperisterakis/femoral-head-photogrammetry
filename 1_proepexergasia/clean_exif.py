"""
Ξαναγραφει ΚΑΘΑΡΟ, ΕΛΑΧΙΣΤΟ EXIF στις cropped εικονες.

ΓΙΑΤΙ:
  Το MakerNote της Apple περιεχει εσωτερικες μετατοπισεις (offsets) σχετικες με
  τη θεση του στο ΑΡΧΙΚΟ EXIF block. Οταν το piexif ξαναγραφει το EXIF, τα bytes
  του MakerNote αντιγραφονται αυτουσια αλλα η θεση τους αλλαζει -> οι μετατοπισεις
  δειχνουν σε λαθος σημεια. Ο αναγνωστης μεταδεδομενων του AliceVision (OIIO)
  μπορει να καταρρευσει προσπαθωντας να τις ακολουθησει.

  Κραταμε ΜΟΝΟ τα πεδια που χρειαζεται το AliceVision για να στησει το intrinsic,
  και πεταμε MakerNote, thumbnail, GPS, Interop και καθε αλλο ιδιοκτητο μπλοκ.

ΧΡΗΣΗ:
    cd D:\\sam2_work\\sam2
    python clean_exif.py

Γραφει μονο EXIF — δεν επανακωδικοποιει pixel.
"""

import os
import glob
import collections
import piexif
from PIL import Image

BASE = r"D:\photogrammetry_st5_iphone"
DIRS = ["Photogrammetry_upper_crop", "Photogrammetry_lower_crop"]

# --- πεδια που ΚΡΑΤΑΜΕ ---
KEEP_0TH = [
    piexif.ImageIFD.Make,
    piexif.ImageIFD.Model,
    piexif.ImageIFD.Orientation,
    piexif.ImageIFD.XResolution,
    piexif.ImageIFD.YResolution,
    piexif.ImageIFD.ResolutionUnit,
    piexif.ImageIFD.DateTime,
]
KEEP_EXIF = [
    piexif.ExifIFD.ExifVersion,
    piexif.ExifIFD.DateTimeOriginal,
    piexif.ExifIFD.DateTimeDigitized,
    piexif.ExifIFD.ExposureTime,
    piexif.ExifIFD.FNumber,
    piexif.ExifIFD.ISOSpeedRatings,
    piexif.ExifIFD.ColorSpace,
    piexif.ExifIFD.FocalLength,             # κρισιμο
    piexif.ExifIFD.FocalLengthIn35mmFilm,   # κρισιμο
    piexif.ExifIFD.PixelXDimension,         # κρισιμο
    piexif.ExifIFD.PixelYDimension,         # κρισιμο
    piexif.ExifIFD.LensMake,
    piexif.ExifIFD.LensModel,
]


def main():
    files = []
    for d in DIRS:
        files += sorted(glob.glob(os.path.join(BASE, d, "*.jpg")))
    print(f"Αρχεια: {len(files)}\n")

    ok = bad = 0
    had_makernote = 0
    summary = collections.Counter()

    for i, f in enumerate(files, 1):
        with Image.open(f) as im:
            w, h = im.size

        try:
            old = piexif.load(f)
        except Exception as e:
            print(f"  ! {os.path.basename(f)}: load -> {e}")
            bad += 1
            continue

        old_exif = old.get("Exif", {})
        old_0th = old.get("0th", {})

        if piexif.ExifIFD.MakerNote in old_exif:
            had_makernote += 1

        new_0th = {t: old_0th[t] for t in KEEP_0TH if t in old_0th}
        new_exif = {t: old_exif[t] for t in KEEP_EXIF if t in old_exif}

        # σιγουρευομαστε για τις διαστασεις
        new_exif[piexif.ExifIFD.PixelXDimension] = w
        new_exif[piexif.ExifIFD.PixelYDimension] = h
        # ο προσανατολισμος να ειναι ρητα 1 (τα pixel ειναι ηδη οπως πρεπει)
        new_0th[piexif.ImageIFD.Orientation] = 1

        clean = {"0th": new_0th, "Exif": new_exif,
                 "GPS": {}, "Interop": {}, "1st": {}, "thumbnail": None}

        try:
            piexif.insert(piexif.dump(clean), f)
            ok += 1
        except Exception as e:
            print(f"  ! {os.path.basename(f)}: insert -> {e}")
            bad += 1
            continue

        # επαληθευση οτι ξαναδιαβαζεται
        try:
            chk = piexif.load(f)
            fl = chk["Exif"].get(piexif.ExifIFD.FocalLength)
            px = chk["Exif"].get(piexif.ExifIFD.PixelXDimension)
            py = chk["Exif"].get(piexif.ExifIFD.PixelYDimension)
            mn = piexif.ExifIFD.MakerNote in chk.get("Exif", {})
            summary[f"focal={fl} dims={px}x{py} makernote={mn}"] += 1
        except Exception as e:
            print(f"  ! {os.path.basename(f)}: reload -> {e}")

        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)}")

    print("\n" + "=" * 64)
    print(f"Καθαριστηκαν      : {ok}")
    if bad:
        print(f"Αποτυχιες         : {bad}")
    print(f"Ειχαν MakerNote   : {had_makernote}")
    print("\nΜΕΤΑ:")
    for k, v in summary.items():
        print(f"   {k}   x{v}")
    print("=" * 64)
    print("\nΣτο Meshroom: File -> New, ξαναφορτωσε τις 202 εικονες,")
    print("ξαναβαλε τα Masks Folders, και τρεξε StructureFromMotion.")


if __name__ == "__main__":
    main()
