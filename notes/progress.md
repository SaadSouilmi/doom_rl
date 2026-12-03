**First attempt:** Using the [QLearning](https://github.com/SaadSouilmi/doom_rl/blob/main/src/py/learning_pytorch.py) 
example for the VizDoom docs.

A game frame in this setting is a gray scale buffer of 640x480:

![640x480 GrayScale frame](gray_scale.png)

We hand as input to the network a 40x30 downsized buffer:

![40x30](downsized_gray_scale.png)

That's the only input that is fed to the agent. 

In VizDoom you have access to multiple different buttons.
In the basic scenarios this agent is trained on the available actions are:

```bash
simpler_basic.cfg : [<Button.MOVE_LEFT: 11>, <Button.MOVE_RIGHT: 10>, <Button.ATTACK: 0>]
rocket_basic.cfg : [<Button.MOVE_LEFT: 11>, <Button.MOVE_RIGHT: 10>, <Button.ATTACK: 0>]
basic.cfg : [<Button.MOVE_LEFT: 11>, <Button.MOVE_RIGHT: 10>, <Button.ATTACK: 0>]
```
The game technically runs on 35fps, our agent holds each action for `frame_repeat=12` frames each time.

The reward system depends on the map that is loaded. All 3 basic configurations share the same reward structure:
- +106 for killing the monster.
- −5 per shot, including shots that hit.
- −1 per game tic.

The example uses this [paper](https://arxiv.org/pdf/1511.06581) as a reference. The input image is fed onto a series
of convolutional layers that output a final feature vector out of the input image. And then two regression heads 
use that feature vector, one that predicts the value function $V_\beta(s)$ and another that predicts the advantage
function $A_\alpha(s, a)$. Both layers are combined to get an estimate of the action value function in the following way:

$$
Q_\theta(s, a) = V_\beta(s) + \left(A_\alpha(s, a) - \frac{1}{|\mathcal A|} \sum_{a'}A_\alpha(s, a')\right)
$$

