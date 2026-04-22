import glob
import os

def clear_old_outputs():
    files = glob.glob("outputs/*.jpg")
    for f in files:
        try:
            os.remove(f)
        except:
            pass