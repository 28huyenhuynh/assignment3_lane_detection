import cv2
import numpy as np
import glob
import os

# Chessboard dimensions (matching professor's sample)
CHECKERBOARD = (6, 9)

# Prepare object points like (0,0,0), (1,0,0), ...,(5,8,0)
objp = np.zeros((CHECKERBOARD[0]*CHECKERBOARD[1], 3), np.float32)
objp[:,:2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1,2)

objpoints = []  # 3d point in real world
imgpoints = []  # 2d points in image plane

def calibrate_camera_from_images(image_paths):
    """
    Calibrate camera using chessboard images (based on professor's sample code).
    Returns camera matrix and distortion coefficients.
    """
    global objpoints, imgpoints

    for fname in image_paths:
        if not os.path.exists(fname):
            print(f"Image not found: {fname}")
            continue

        img = cv2.imread(fname)
        if img is None:
            print(f"Could not read image: {fname}")
            continue

        # Resize for processing (optional, but matches professor's code)
        img = cv2.resize(img, (400, 400))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD,
            cv2.CALIB_CB_ADAPTIVE_THRESH +
            cv2.CALIB_CB_FAST_CHECK +
            cv2.CALIB_CB_NORMALIZE_IMAGE)

        if ret == True:
            objpoints.append(objp)
            corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1),
                criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            imgpoints.append(corners2)
            print(f"Found corners in: {os.path.basename(fname)}")

            # Optional: show corners for verification
            img_disp = img.copy()
            cv2.drawChessboardCorners(img_disp, CHECKERBOARD, corners2, ret)
            cv2.imshow('Corners', img_disp)
            cv2.waitKey(500)  # Show for 500ms
        else:
            print(f"No corners found in: {os.path.basename(fname)}")

    cv2.destroyAllWindows()

    # Calibration: need at least one good set of corners
    if len(objpoints) > 0:
        print(f"Calibrating with {len(objpoints)} images...")
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

        if ret:
            print("Calibration successful!")
            print("Camera matrix:\n", mtx)
            print("Distortion coefficients:\n", dist)
            return mtx, dist
        else:
            print("Calibration failed!")
            return None, None
    else:
        print("No valid chessboard images found for calibration.")
        return None, None

if __name__ == "__main__":
    # Look for calibration images
    calibration_images = glob.glob("calib_*.jpg") + glob.glob("calib_*.png") + \
                        glob.glob("chessboard_*.jpg") + glob.glob("chessboard_*.png")

    if not calibration_images:
        print("No calibration images found!")
        print("\nTo calibrate your camera (following professor's method):")
        print("1. Print a chessboard pattern with 6x9 squares (7x10 internal corners)")
        print("2. Take 10-20 photos from different angles using the same camera as your lane images")
        print("3. Save them as 'calib_001.jpg', 'calib_002.jpg', etc. in this folder")
        print("4. Run this script again")
        print("\nNote: The chessboard should be clearly visible and well-lit")
        exit()

    print(f"Found {len(calibration_images)} calibration images")
    camera_matrix, dist_coeffs = calibrate_camera_from_images(calibration_images)

    if camera_matrix is not None:
        print("\n" + "="*50)
        print("UPDATE YOUR lane_detection.py WITH THESE VALUES:")
        print("="*50)
        print("# Replace the CAMERA_MATRIX and DIST_COEFFS in lane_detection.py")
        print(f"CAMERA_MATRIX = np.array({camera_matrix.tolist()}, dtype=np.float32)")
        print(f"DIST_COEFFS = np.array({dist_coeffs.flatten().tolist()}, dtype=np.float32)")
        print("USE_CALIBRATION = True")
        print("="*50)

        # Test undistortion on first image
        print("\nTesting undistortion...")
        test_img = cv2.imread(calibration_images[0])
        if test_img is not None:
            h, w = test_img.shape[:2]
            newcam_mtx, roi = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w,h), 1, (w,h))
            undistorted = cv2.undistort(test_img, camera_matrix, dist_coeffs, None, newcam_mtx)
            cv2.imwrite('calibration_test_undistorted.jpg', undistorted)
            print("Saved test undistorted image: calibration_test_undistorted.jpg")