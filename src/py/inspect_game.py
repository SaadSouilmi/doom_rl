import os

import numpy as np
import skimage.transform
import vizdoom as vzd
import matplotlib.pyplot as plt
import cv2

config_file_path = os.path.join(vzd.scenarios_path, "deadly_corridor.cfg")

def create_simple_game():
    print("Initializing doom...")
    game = vzd.DoomGame()
    game.load_config(config_file_path)
    game.set_window_visible(False)
    game.set_mode(vzd.Mode.PLAYER)
    game.set_screen_format(vzd.ScreenFormat.GRAY8)
    game.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
    game.set_depth_buffer_enabled(True)
    game.init()
    print("Doom initialized.")

    return game

resolution = (30, 45)

def preprocess(img):
    """Down samples image to resolution"""
    img = skimage.transform.resize(img, resolution)
    img = img.astype(np.float32)
    img = np.expand_dims(img, axis=0)
    return img

if __name__ == "__main__":
    game = create_simple_game()
    game.new_episode()
    state = game.get_state()
    print(state.depth_buffer is None)

