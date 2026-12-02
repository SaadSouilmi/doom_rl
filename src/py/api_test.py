import os

import vizdoom as vzd

def main() -> None:
    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.scenarios_path, "deadly_corridor.cfg"))
    game.set_window_visible(True)
    game.init()
    buttons = game.get_available_buttons()
    forward = [int(button == vzd.Button.MOVE_FORWARD) for button in buttons]
    for _ in range(1000):
       state = game.get_state()
       #action = policy(state)  # this is where you would insert your policy
       reward = game.make_action(forward)

       if game.is_episode_finished():
          game.new_episode()

    game.close()

if __name__ == "__main__":
    main()
