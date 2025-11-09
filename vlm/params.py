
"""
Parameters for real robot object navigation deployment
"""

# Robot states
class ROBOT_STATE:
    IDLE = 0
    MOVING = 1
    EXPLORING = 2
    OBJECT_FOUND = 3
    GOAL_REACHED = 4
    FAILED = 5

# Robot actions
class ACTION:
    STOP = 0
    FORWARD = 1
    BACKWARD = 2
    LEFT = 3
    RIGHT = 4

# Result types
class RESULT_TYPES:
    SUCCESS = 0
    FAILURE = 1
    TIMEOUT = 2

# Object categories for different robot types
OBJECT_CATEGORIES = {
    'turtlebot3': ['chair', 'table', 'door', 'person'],
    'jackal': ['chair', 'table', 'door', 'person', 'box', 'plant'],
    'fetch': ['chair', 'table', 'door', 'person', 'cup', 'book'],
    'default': ['object']
}
