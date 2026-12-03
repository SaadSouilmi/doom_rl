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

def available_actions(config_file: str) -> list:
    config_file_path = os.path.join(vzd.scenarios_path, config_file)
    game = vzd.DoomGame()
    game.load_config(config_file_path)
    game.set_window_visible(False)
    game.set_mode(vzd.Mode.PLAYER)

    return game.get_available_buttons()
    
if __name__ == "__main__":
    game = create_simple_game()
    game.new_episode()
    state = game.get_state()

    frame = state.screen_buffer
    fig, ax = plt.subplots()
    ax.imshow(frame)
    fig.savefig("notes/gray_scale.png", dpi=300)

    fig, ax = plt.subplots()
    ax.imshow(preprocess(frame)[0])
    fig.savefig("notes/downsized_gray_scale.png", dpi=300)

    print("simpler_basic.cfg :", available_actions("simpler_basic.cfg"))
    print("rocket_basic.cfg :", available_actions("rocket_basic.cfg"))
    print("basic.cfg :", available_actions("basic.cfg"))
    
