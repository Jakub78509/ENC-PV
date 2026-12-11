import cv2

# vezmi pouze V (druhá hodnota) a udělej GRAY
def to_v(img_rgb):
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)[:, :, 2]

# kanál V s mediánovým filtrem proti prachu
def preprocess(img_rgb, ksize=5):
    return cv2.medianBlur(to_v(img_rgb), ksize)
