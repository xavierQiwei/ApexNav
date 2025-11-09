

import rospy
from geometry_msgs.msg import Twist, PoseStamped


class RobotController:
    """Controller for real robot movement and navigation"""
    
    def __init__(self):
        self.current_pose = None
        self.target_pose = None
        self.is_moving = False
        
    def move_to_pose(self, target_pose):
        """Move robot to target pose"""
        self.target_pose = target_pose
        self.is_moving = True
        
        # Implement path planning and execution
        rospy.loginfo(f"Moving to target pose: {target_pose}")
        
    def stop_movement(self):
        """Stop robot movement immediately"""
        stop_cmd = Twist()
        cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        cmd_vel_pub.publish(stop_cmd)
        self.is_moving = False
        rospy.loginfo("Robot movement stopped")
        
    def get_current_pose(self):
        """Get current robot pose"""
        try:
            msg = rospy.wait_for_message('/odom', PoseStamped, timeout=1.0)
        self.current_pose = msg
        return msg
        
    def is_goal_reached(self, tolerance=0.1):
        """Check if robot has reached target pose within tolerance"""
        if self.current_pose and self.target_pose:
            # Simple distance check
            dx = self.current_pose.pose.position.x - self.target_pose.pose.position.x
            dy = self.current_pose.pose.position.y - self.target_pose.pose.position.y
            distance = (dx**2 + dy**2)**0.5
            return distance < tolerance
        return False
