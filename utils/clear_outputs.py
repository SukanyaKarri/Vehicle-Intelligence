def clear_old_outputs():
    import glob
    import os

    folders = ["outputs/original", "outputs/yolo_detections", "outputs/overlay", "outputs/gradcam"]

    for folder in folders:
        files = glob.glob(f"{folder}/*.jpg")
        for f in files:
            try:
                os.remove(f)
            except:
                pass