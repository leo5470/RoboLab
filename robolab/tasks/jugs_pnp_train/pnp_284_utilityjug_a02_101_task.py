# jugs_pnp training collection layout 101 (copied from single_pnp _00; only the scene differs).
# Scene: assets/scenes/simple_pnp/pnp_284_utilityjug_a02_101.usda

from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import object_resting_in_container, pick_and_place
from robolab.core.task.task import Task


@configclass
class SimplePnp284UtilityjugA02101Terminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(
        func=object_resting_in_container,
        params={
            "object": 'utilityjug_a02',
            "container": "grey_bin",
            "gripper_name": "gripper",
            "exclude_contact_with": "table",
            "settle_time_s": 0.5,
            "linear_threshold": 0.05,
            "angular_threshold": 0.5,
            "position_tolerance": 0.001,
            "rotation_tolerance_deg": 0.5,
            "speed_source": "pose",
        },
    )


@dataclass
class SimplePnp284UtilityjugA02101Task(Task):
    contact_object_list = ['utilityjug_a02', "grey_bin", "table"]
    scene = import_scene("simple_pnp/pnp_284_utilityjug_a02_101.usda", contact_object_list)
    terminations = SimplePnp284UtilityjugA02101Terminations
    instruction = {
        "default": 'Pick up the jug and place it in the grey bin.',
        "vague": 'Put the item in the bin.',
        "specific": 'Grasp the jug from the tabletop and release it inside the grey bin.',
    }
    episode_length_s: int = 50
    attributes = ["semantics"]
    subtasks = [
        pick_and_place(
            object=['utilityjug_a02'],
            container="grey_bin",
            logical="all",
            score=1.0,
            placement_func=object_resting_in_container,
            placement_params={
                "exclude_contact_with": "table",
                "settle_time_s": 0.5,
                "linear_threshold": 0.05,
                "angular_threshold": 0.5,
                "position_tolerance": 0.001,
                "rotation_tolerance_deg": 0.5,
                "speed_source": "pose",
            },
        )
    ]
