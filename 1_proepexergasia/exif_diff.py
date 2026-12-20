"""
Βρισκει ΠΟΙΑ πεδια EXIF διαφερουν μεταξυ των cropped εικονων.
Αυτα ειναι που κανουν το AliceVision να δημιουργει >1 intrinsic group.

ΧΡΗΣΗ:
    cd D:\\sam2_work\\sam2
    python exif_diff.py
"""

import os
import glob
import collections
import piexif

BASE = r"D:\photogrammetry_st5_iphone"
DIRS = ["Photogrammetry_upper_crop", "Photogrammetry_lower_crop"]

# πεδια που ΔΕΝ μας ενδιαφερουν (αλλαζουν φυσιολογικα σε καθε ληψη)
IGNORE_NAMES = {
    "DateTime", "DateTimeOriginal", "DateTimeDigitized", "SubSecTime",
    "SubSecTimeOriginal", "SubSecTimeDigitized", "ExposureTime",
    "ShutterSpeedValue", "BrightnessValue", "ImageUniqueID",
    "GPSLatitude", "GPSLongitude", "GPSAltitude", "GPSTimeStamp",
    "GPSDateStamp", "GPSSpeed", "GPSImgDirection", "GPSDestBearing",
    "GPSHPositioningError", "MakerNote", "UserComment",
    "ISOSpeedRatings", "PhotographicSensitivity", "ApertureValue",
    "ExposureBiasValue", "MeteringMode", "Flash", "WhiteBalance",
    "SceneCaptureType", "SubjectArea", "CompositeImage",
}


def tag_name(ifd, tag):
    try:
        return piexif.TAGS[ifd][tag]["name"]
    except Exception:
        return f"{ifd}:{tag}"


def main():
    files = []
    src = {}
    for d in DIRS:
        fs = sorted(glob.glob(os.path.join(BASE, d, "*.jpg")))
        for f in fs:
            src[f] = d
        files += fs
    print(f"Αρχεια: {len(files)}\n")

    values = collections.defaultdict(lambda: collections.defaultdict(list))

    for f in files:
        try:
            ex = piexif.load(f)
        except Exception as e:
            print(f"  ! {os.path.basename(f)}: {e}")
            continue
        for ifd in ("0th", "Exif", "GPS", "Interop"):
            for tag, val in ex.get(ifd, {}).items():
                name = tag_name(ifd, tag)
                if name in IGNORE_NAMES:
                    continue
                key = f"{ifd}.{name}"
                v = str(val)
                if len(v) > 60:
                    v = v[:60] + "..."
                values[key][v].append(src[f])

    print("=" * 70)
    print("ΠΕΔΙΑ ΠΟΥ ΔΙΑΦΕΡΟΥΝ")
    print("=" * 70)
    found = False
    for key in sorted(values):
        vals = values[key]
        if len(vals) > 1:
            found = True
            print(f"\n{key}")
            for v, srcs in sorted(vals.items(), key=lambda kv: -len(kv[1])):
                c = collections.Counter(srcs)
                breakdown = ", ".join(f"{k}={n}" for k, n in sorted(c.items()))
                print(f"   {v!r:40s}  x{len(srcs):4d}   ({breakdown})")
    if not found:
        print("\nΚανενα πεδιο δεν διαφερει.")
        print("Το split προερχεται αλλου — δες το πανελ Intrinsics στο CameraInit.")

    # πεδια-κλειδια για ενημερωση
    print("\n" + "=" * 70)
    print("ΠΕΔΙΑ-ΚΛΕΙΔΙΑ (ιδια ή οχι)")
    print("=" * 70)
    for key in ("0th.Make", "0th.Model", "0th.Orientation",
                "Exif.LensModel", "Exif.LensMake", "Exif.BodySerialNumber",
                "Exif.LensSerialNumber", "Exif.FocalLength",
                "Exif.FocalLengthIn35mmFilm", "Exif.PixelXDimension",
                "Exif.PixelYDimension"):
        if key in values:
            vs = values[key]
            state = "ΔΙΑΦΕΡΕΙ" if len(vs) > 1 else "ιδιο"
            first = list(vs.keys())[0]
            print(f"  {key:32s} {state:9s} {first if len(vs)==1 else list(vs.keys())}")
        else:
            print(f"  {key:32s} (απον)")


if __name__ == "__main__":
    main()
