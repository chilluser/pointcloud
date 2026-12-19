import numpy as np
from PIL import Image
from PIL.ExifTags import IFD, GPS
from pillow_heif import register_heif_opener
from pathlib import Path
from haversine import haversine, Unit
from itertools import combinations
import cv2
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree


# Sources:
# https://www.geeksforgeeks.org/python/how-to-extract-image-metadata-in-python/

register_heif_opener()
IMAGE_DIR = "Images"
FIG_DIR = "Figures"

def load_image_records(image_directory=IMAGE_DIR):

    image_paths = []
    for file in sorted(Path(image_directory).iterdir()):
        if file.suffix.lower() == ".heic": 
            image_paths.append(file)

    image_records = {}
    image_id = 0
    for photo_path in image_paths:
        img = Image.open(str(photo_path))
        gps_ifd = img.getexif().get_ifd(IFD.GPSInfo)   # GPS sub-IFD (latitude/longitude/etc.)
        exif_ifd = img.getexif().get_ifd(IFD.Exif)     # Exif sub-IFD (focal length etc.)

        record = [
            gps_ifd[GPS.GPSLatitude],                    # index 0: GPS latitude in DMS
            gps_ifd[GPS.GPSLongitude],                   # index 1: GPS longitude in DMS
            gps_ifd[GPS.GPSLatitudeRef],                 # index 2: 'N' or 'S'
            gps_ifd[GPS.GPSLongitudeRef],                # index 3: 'E' or 'W'
            exif_ifd.get(0xA405),                        # index 4: focal length in 35mm-equivalent mm
            exif_ifd,                                    # index 5: raw Exif sub-IFD dict (for compute_f_px)
            float(gps_ifd.get(GPS.GPSHPositioningError, 5.0)),  # index 6: GPS positioning error in metres
        ]
        image_records[image_id] = record
        image_id += 1
    
    return image_records, image_paths


def process_image_record(record):

    lat_dms, lon_dms = record[0], record[1]
    lat_ref, lon_ref = record[2], record[3]   # 'N'/'S', 'E'/'W'
    focal_mm, exif_ifd, gps_error_m = record[4], record[5], record[6]

    lat = dms_to_degrees(lat_dms)
    lon = dms_to_degrees(lon_dms)
    if lat_ref == "S":
        lat = -lat
    if lon_ref == "W":
        lon = -lon
    return (float(lat), float(lon), lat_ref, lon_ref, focal_mm, exif_ifd, gps_error_m)


def dms_to_degrees(data):

    deg, minute, sec = data
    return deg + (minute / 60) + (sec / 3600)


def detect_features_and_match(image_paths):

    feature_detector = cv2.SIFT_create(nfeatures=0)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    cv2.setRNGSeed(0)
    gray_images = []
    for image_path in image_paths:
        img = Image.open(image_path).convert("L")
        gray_images.append(np.array(img))

    features = {}
    for image_id, img in enumerate(gray_images):
        keypoints, descriptors = feature_detector.detectAndCompute(img, None)
        features[image_id] = [keypoints, descriptors]

    candidate_matches = {}
    for (id1, data1), (id2, data2) in combinations(features.items(), 2):
        desc1, desc2 = data1[1], data2[1]
        candidate_matches[(id1, id2)] = [m[0] for m in matcher.knnMatch(desc1, desc2, k=2) if m[0].distance < 0.75 * m[1].distance]
    return candidate_matches, features, gray_images


def ransac_filter(candidate_matches, features, Ks):

    MIN_INLIERS = 20
    inlier_matches = {}
    for (id1, id2), match_list in candidate_matches.items():

        if len(match_list) < 8:
            inlier_matches[(id1, id2)] = []
            continue

        kp1, kp2 = features[id1][0], features[id2][0]   # keypoints in image 1 and image 2
        pts1 = np.float32([kp1[m.queryIdx].pt for m in match_list])   # pixel coords in image 1
        pts2 = np.float32([kp2[m.trainIdx].pt for m in match_list])   # pixel coords in image 2

        K1, K2 = Ks[id1], Ks[id2]
        n1, n2 = normalise(pts1, K1), normalise(pts2, K2)
        thr = 2.5 / ((K1[0, 0] + K2[0, 0]) / 2)
        E, mask = cv2.findEssentialMat(n1, n2, np.eye(3), method=cv2.USAC_MAGSAC, prob=0.999, threshold=thr)
        if E is None:
            inlier_matches[(id1, id2)] = []
            continue

        _, R, t, pose_mask = cv2.recoverPose(E[:3], n1, n2, np.eye(3), mask=mask.copy())
        keep = pose_mask.ravel() > 0
        epipolar_inliers = [m for m, k in zip(match_list, keep) if k]

        clean_matches = motion_consistency(epipolar_inliers, kp1, kp2)

        inlier_matches[(id1, id2)] = clean_matches if len(clean_matches) >= MIN_INLIERS else []
    return inlier_matches


def motion_consistency(match_list, kp1, kp2, k=8, rel_tol=0.25, min_px=15):

    if len(match_list) <= k:return match_list
    
    p1 = np.float32([kp1[m.queryIdx].pt for m in match_list])   # pixel coords in image 1
    p2 = np.float32([kp2[m.trainIdx].pt for m in match_list])   # pixel coords in image 2
    flow = p2 - p1                                             # per-match displacement vector

    distances, neighbour_id = cKDTree(p1).query(p1, k=k + 1)   # each point's k+1 nearest neighbours in image 1
    med = np.median(flow[neighbour_id[:, 1:]], axis=1)         # median displacement of the neighbours (skip self at index 0)
    err = np.linalg.norm(flow - med, axis=1)                   # how far this match's displacement deviates from the local median
    tol = np.maximum(rel_tol * np.linalg.norm(med, axis=1), min_px)   # tolerance = relative % of neighbour motion, floored at min_px
    return [m for m, ok in zip(match_list, err < tol) if ok]


def plot_matches(inlier_matches, features, gray_images):

    for (id1, id2), match_list in inlier_matches.items():

        if len(match_list) == 0: continue

        img1, img2 = gray_images[id1], gray_images[id2]
        kp1, kp2 = features[id1][0], features[id2][0]
        
        match_list = sorted(match_list, key=lambda x: x.distance)   # sort by matching distance for consistent drawing

        drawn_img = cv2.drawMatches(img1, kp1, img2, kp2, match_list, None, matchesThickness=8, flags=cv2.DrawMatchesFlags_DEFAULT)
        
        raw_pair = cv2.drawMatches(img1, kp1, img2, kp2, [], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

        def to_rgb(img): return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img

        fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(15, 14))
        ax_top.imshow(to_rgb(drawn_img), cmap="gray")
        ax_top.set_title(f"Feature Matches: Image {id1} <---> Image {id2}  ({len(match_list)} matches)")
        ax_top.axis("off")
        ax_bot.imshow(to_rgb(raw_pair), cmap="gray")
        ax_bot.set_title(f"Raw Images: Image {id1} | Image {id2}")
        ax_bot.axis("off")
        plt.show()


def compute_f_px(exif_ifd, w, h, sensor_width_mm=None):

    f_equiv = exif_ifd.get(0xA405)          # FocalLengthIn35mmFilm, in mm (None if absent)

    pixel_count = max(w, h)                # number of pixels along the FOV axis

    if f_equiv is not None: return f_equiv * pixel_count / 36.0

    f_actual = exif_ifd.get(0x4210) or exif_ifd.get(0x920a)  

    if f_actual is not None: return f_actual * pixel_count / sensor_width_mm

    raise ValueError("No usable focal length in EXIF (neither 0xA405 nor 0x4210/0x920a).")


def build_camera_matrix(image_records, gray_images):

    Ks={}
    for image_id, record in image_records.items():       # iterate every image
        h, w = gray_images[image_id].shape               # decode image height and width in pixels
        f_px = compute_f_px(record[5], w, h)              # focal length in pixels (robust, no hardcoding)
        Ks[image_id] = np.array([[f_px,0.0,w/2],[0.0,f_px,h/2],[0.0,0.0,1.0]], dtype=np.float64)                             
    return Ks                                             

def normalise(pts, K): return cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), K, None).reshape(-1, 2)

def reconstruct_pair(id1, id2, inlier_matches, features, Ks, image_records, gray_images, out="cloud.ply", baseline_override=None):
    
    match_list = inlier_matches[(id1, id2)]

    if len(match_list) < 50: return None, None, None, None, None

    kp1, kp2 = features[id1][0], features[id2][0]
    pts1 = np.float64([kp1[m.queryIdx].pt for m in match_list])   # pixel coords in image 1
    pts2 = np.float64([kp2[m.trainIdx].pt for m in match_list])   # pixel coords in image 2

    K1, K2 = Ks[id1], Ks[id2]
    n1, n2 = normalise(pts1, K1), normalise(pts2, K2)
    thr = 2.5 / ((K1[0, 0] + K2[0, 0]) / 2)
    E, mask = cv2.findEssentialMat(n1, n2, np.eye(3), method=cv2.USAC_MAGSAC, prob=0.999, threshold=thr)
    _, R, t, pose_mask = cv2.recoverPose(E[:3], n1, n2, np.eye(3), mask=mask.copy())
    keep = pose_mask.ravel() > 0
    pts1, pts2, n1, n2 = pts1[keep], pts2[keep], n1[keep], n2[keep]

    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([R, t])
    Xh = cv2.triangulatePoints(P1, P2, n1.T, n2.T)
    X = (Xh[:3] / Xh[3]).T                     

    ok = (X[:, 2] > 0) & ((R @ X.T + t)[2] > 0)
    X, pts1, pts2 = X[ok], pts1[ok], pts2[ok]

    # Generated with Claude (Opus 5.5, 2026-12-14): reprojection error and GPS scale uncertainty
    proj, _ = cv2.projectPoints(X, cv2.Rodrigues(R)[0], t, K2, None)
    reproj_err = np.linalg.norm(proj.reshape(-1, 2) - pts2, axis=1)
    baseline_m = baseline_override or haversine(image_records[id1][:2], image_records[id2][:2], unit=Unit.METERS)
    gps_err = np.hypot(image_records[id1][6], image_records[id2][6])
    print(f"reprojection error {np.median(reproj_err):.2f} px, baseline {baseline_m:.2f} m, "
        f"GPS scale uncertainty ±{gps_err / baseline_m * 100:.0f}%")


    
    X *= baseline_m

    return X, R, t, baseline_m, pts1

def median_distance(X,pts1, x0, y0 , x1, y1):
    sel = (pts1[:,0] >= x0) & (pts1[:,0] <=x1) & (pts1[:,1] >=y0) & (pts1[:,1] <=y1)
    return np.median(np.linalg.norm (X[sel], axis=1)), int(sel.sum())


# --------------------- main pipeline ---------------------
image_records, image_paths = load_image_records(IMAGE_DIR)

image_records = {k: process_image_record(v) for k, v in image_records.items()}   # convert DMS -> decimal degrees

pair_distances = [(id1, id2, haversine((data1[0], data1[1]), (data2[0], data2[1]), unit=Unit.METERS)) for (id1, data1), (id2, data2) in combinations(image_records.items(), 2)]

candidate_matches, features, gray_images = detect_features_and_match(image_paths)

Ks = build_camera_matrix(image_records, gray_images)

inlier_matches = ransac_filter(candidate_matches, features, Ks)

X, R, t, baseline, pts1 = reconstruct_pair(0, 1, inlier_matches, features, Ks, image_records, gray_images)

K_last = Ks[max(Ks)]
Ks_shared = {i: K_last for i in Ks}
X_before, _, _, _, pts1_before = reconstruct_pair(0, 1, inlier_matches, features, Ks_shared, image_records, gray_images)

if X is not None:
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(X[:, 0], X[:, 2], -X[:, 1], s=4)
    ax.set_xlabel("x [m]"); ax.set_ylabel("depth [m]"); ax.set_zlabel("up [m]")
    ax.set_aspect("equal")
    plt.show()


plot_matches(inlier_matches, features, gray_images)
