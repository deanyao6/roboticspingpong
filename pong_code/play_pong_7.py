''' Pong Project
   Node:        /trajectory
   Publish:     /joint_states           sensor_msgs/JointState
                /pose                   geometry_msgs.msg/PoseStamped
                /twist                  geometry_msgs.msg/TwistStamped

'''

import rclpy
import numpy as np
import tf2_ros

from math               import pi, sin, cos, acos, atan2, sqrt, fmod, exp

from asyncio            import Future
from rclpy.node         import Node
from geometry_msgs.msg  import PoseStamped, TwistStamped
from geometry_msgs.msg  import TransformStamped
from sensor_msgs.msg    import JointState
from std_msgs.msg       import Header, Float64

# Grab the Utilities
from utils.TransformHelpers     import *
from utils.TrajectoryUtils      import *

# Grab the general fkin from HW5 P6.
from hw5code.KinematicChain     import KinematicChain

# ball stuff
from std_msgs.msg           import ColorRGBA
from visualization_msgs.msg import Marker



#
#   Trajectory Generator Node Class
#
#   This inherits all the standard ROS node stuff, but adds an
#   update() method to be called regularly by an internal timer and a
#   shutdown method to stop the timer.
#
#   Arguments are the node name and a future object (to force a shutdown).
#
class TrajectoryNode(Node):
    # Initialization.
    def __init__(self, name, future):
        # Initialize the node and store the future object (to end).
        super().__init__(name)
        self.future = future

        ##############################################################
        # INITIALIZE YOUR TRAJECTORY DATA!

        # Define the list of joint names MATCHING THE JOINT NAMES IN THE URDF!
        self.jointnames=['theta1','theta2','theta3','theta4','theta5','theta6','theta7']

        # Set up the kinematic chain object.
        self.chain = KinematicChain(self, 'world', 'tip', self.jointnames)

        # Define the matching initial joint/task positions.
        self.q0 = np.radians(np.array([0, -60, 0, 120, 90, 0, -90]))
        (self.p0, self.R0, _, _) = self.chain.fkin(self.q0)

        self.qc = self.q0
        self.qcdot = np.zeros(7)
        self.errP = np.zeros(3)
        self.errR = np.zeros(3)
        self.errS = np.zeros(7)
        self.lamR = 10
        self.lamP = 10
        self.lamS = 10


        # ball and paddle dims
        self.rball = 0.02
        self.rpaddle = 0.08
        self.hpaddle = 0.016

        # bounce coeff
        self.e = 0.8
        self.grav = np.array([0.0, 0.0, -9.8])

        # ball launch stuff
        self.plaunch = np.array([0.0, 2.75, 0.75])
        self.vlaunch = 3.5
        self.ycontact = 0.3
        self.Tswing = 0.5
        self.rng = np.random.default_rng()


        ##############################################################
        # Setup the logistics of the node:
        # Add publishers to send the joint and task commands.  Also
        # add a TF broadcaster, so the desired pose appears in RVIZ.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubpose  = self.create_publisher(PoseStamped, '/pose', 10)
        self.pubtwist = self.create_publisher(TwistStamped, '/twist', 10)
        self.tfbroad  = tf2_ros.TransformBroadcaster(self)

        # ball publish
        self.pubball = self.create_publisher(Marker, '/visualization_marker', 10)

        # Wait for a connection to happen.  This isn't necessary, but
        # means we don't start until the rest of the system is ready.
        self.get_logger().info("Waiting for a /joint_states subscriber...")
        while(not self.count_subscribers('/joint_states')):
            pass

        # Set up the timer to update at 100Hz, with (t=0) occuring in
        # the first update cycle (dt) from now.
        self.dt    = 0.01                       # 100Hz.
        self.t     = -self.dt                   # Seconds since start
        self.now   = self.get_clock().now()     # ROS time since 1970
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Running with dt of %f seconds (%fHz)" %
                               (self.dt, 1/self.dt))

        self.new_shot()

    # Shutdown
    def shutdown(self):
        # Destroy the timer, then shut down the node.
        self.timer.destroy()
        self.destroy_node()

    def pick_launch(self):
        g = -self.grav[2]
        D = self.plaunch[1] - self.ycontact
        h0 = self.plaunch[2] - self.rball
        while True:
            theta = self.rng.uniform(0.0, np.radians(60)) # launch angle
            psi   = self.rng.uniform(-np.radians(8), np.radians(8))     # sideways aim

            vh = self.vlaunch * np.cos(theta) # horizontal speed
            vz0 = self.vlaunch * np.sin(theta) # vertical speed
            T = D / (vh * np.cos(psi)) # time to reach the contact plane
            w = np.sqrt(vz0**2 + 2*g*h0) # speed into the floor
            t1 = (vz0 + w) / g # time of first bounce
            t2 = t1 + 2*self.e*w / g # time of second bounce
            tau = T - t1 # time since the bounce, at the plane
            x = self.plaunch[0] + D * np.tan(psi)
            z = self.rball + self.e*w*tau - 0.5*g*tau**2

            if (t1 < T < t2) and (x**2 + (z-0.6)**2 < 0.45**2) and (T > self.Tswing):
                break

        self.v0       = np.array([vh*np.sin(psi), -vh*np.cos(psi), vz0])
        self.t1       = t1
        self.wbounce  = w
        self.Tcontact = T
        return np.array([x, self.ycontact, z])           

    def ball_flight(self, t):
        g = -self.grav[2]
        if t <= self.t1:
            p = self.plaunch + self.v0*t + 0.5*self.grav*t**2
            v = self.v0 + self.grav*t
        else:
            tau = t - self.t1
            p = np.array([self.plaunch[0] + self.v0[0]*t,
                          self.plaunch[1] + self.v0[1]*t,
                          self.rball + self.e*self.wbounce*tau - 0.5*g*tau**2])
            v = np.array([self.v0[0], self.v0[1], self.e*self.wbounce - g*tau])
        return p, v

    def new_shot(self):
        # Predict ball contact position and time
        self.pF = self.pick_launch()

        # Desired paddle orientation and velocity at contact
        # forehand vs backhand determined by x pos of ball
        if self.pF[0] >= 0:
            self.RF = np.eye(3)
        else:
            self.RF = np.eye(3)
            # self.RF = Rotz(pi)

        self.vF = np.array([0.0, 1.0, 0.25])
        self.wF = np.zeros(3)

        # Follow-through position
        self.pEnd = self.pF + 0.25 * self.vF

        # Reset task-space errors
        self.errP = np.zeros(3)
        self.errR = np.zeros(3)

        # Reset ball position and velocity
        self.pball = self.plaunch.copy()
        self.vball = self.v0.copy()

        # Reset shot variables
        self.t_ball_launched = self.t
        self.dnprev = 1.0
        self.hit = False
        self.returning = False



    # Update - send a new joint command every time step.
    def update(self):
        # Increment time.  We do so explicitly to avoid system jitter.
        self.t   = self.t   + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)

        ##############################################################
        # COMPUTE THE TRAJECTORY AT THIS TIME INSTANCE.

        t = self.t - self.t_ball_launched
        if t >= self.Tcontact + 1:
            self.new_shot()
            t = 0.0

        # # Stop after 15 sec.
        if self.t > 24.0:
            self.future.set_result("Trajectory has ended")
            return
        
        # Hitting the ball, then slowing the paddle down to zero, then returning to home
        if t < self.Tcontact:
            pd, vd = spline(t, self.Tcontact, self.p0, self.pF, np.zeros(3), self.vF)

            s, sdot = goto(t, self.Tcontact, 0.0, 1.0)
            Rd = Rinter(self.R0, self.RF, s)
            wd = winter(self.R0, self.RF, sdot)
        else:
            # Save joint configuration and velocity at transition
            if not self.returning:
                self.qReturn = self.qc.copy()
                self.qdotReturn = self.qcdot.copy()
                self.returning = True

            qc, qcdot = spline(t - self.Tcontact, 1, self.qReturn, self.q0, self.qdotReturn, np.zeros(7))
            pd, Rd, Jv, Jw = self.chain.fkin(qc)
            vd = Jv @ qcdot
            wd = Jw @ qcdot


        
        # Grab the last joint command position and task error.
        qclast = self.qc
        eRlast = self.errR
        ePlast = self.errP
        eSlast = self.errS

        if not self.returning:
            # Compute the inverse kinematics
            ptip, Rtip, Jv, Jw = self.chain.fkin(qclast)
            J = np.vstack((Jv, Jw))
            
            gamma = 0.03
            Jpinv = np.linalg.inv(J.T @ J + gamma**2 * np.eye(7)) @ J.T
            # Jpinv = np.linalg.pinv(J)
            comb_vec = np.concatenate((vd + self.lamP * ePlast, wd + self.lamR * eRlast))

            # null_space = np.eye(J.shape[1]) - (Jpinv @ J)
            # qdot_sec = self.lamS * eSlast

            # qcdot = (Jpinv @ comb_vec) + (null_space @ qdot_sec)
            qcdot = (Jpinv @ comb_vec)

            # Integrate the joint position.
            qc = qclast + self.dt * qcdot

        # Compute the error (to be used next cycle).
        ptip, Rtip, Jv, Jw = self.chain.fkin(qc)
        self.errR = eR(Rd, Rtip)
        self.errP = ep(pd, ptip)
        self.errS = self.q0 - qc
        # Save the joint command position and task error.
        self.qc = qc
        self.qcdot = qcdot














        if (not self.hit) and t <= self.Tcontact:
            self.pball, self.vball = self.ball_flight(t)     # exact flight before contact
        else:
            self.vball = self.vball + self.dt * self.grav    # your existing stepping
            self.pball = self.pball + self.dt * self.vball
            if self.pball[2] < self.rball and self.vball[2] < 0:
                self.vball[2] = -self.e * self.vball[2]

        n = Rd[:,1] # vector normal to the tip (paddle)
        r = self.pball - pd # ball relative to paddle center
        dn = r @ n # how far the ball is from the paddle face - measured straight out
        dr = np.linalg.norm(r - dn * n) # how far from the middle of the paddle face the ball is - mesaured along the paddle
        vpad = vd + np.cross(wd, r) # paddle velo at the ball
        vn = (self.vball - vpad) @ n # velo of the ball relative to the paddle

        # if (ball touches the plane of the paddle) and (ball is within the area of the paddle face) and (ball and paddle are moving towards each other)
        # if (abs(dn) < self.rball + self.hpaddle/2) and (dr < self.rpaddle) and (vn * dn < 0):
        #     self.vball = self.vball - (1 + self.e) * vn * n
        #     self.hit = True
        # if already hit
        # if self.hit:
        #     self.vball = self.vball + self.dt * self.grav
        #     self.pball = self.pball + self.dt * self.vball
        #     # hit the ground, so bounce
        #     if self.pball[2] < self.rball and self.vball[2] < 0:
        #         self.vball[2] = -self.e * self.vball[2]

        if (dn < self.rball + self.hpaddle/2) and (self.dnprev > 0) and (dr < self.rpaddle) and (vn < 0):
            self.vball = self.vball - (1 + self.e) * vn * n
            self.hit = True
        self.dnprev = dn


        ##############################################################
        # Finish by publishing the data (joint and task commands).
        #  qc and qcdot = Joint Commands  as  /joint_states  to view/plot
        #  pd and Rd    = Task pos/orient as  /pose & TF     to view/plot
        #  vd and wd    = Task velocities as  /twist         to      plot
        header=Header(stamp=self.now.to_msg(), frame_id='world')
        self.pubjoint.publish(JointState(
            header=header,
            name=self.jointnames,
            position=qc.tolist(),
            velocity=qcdot.tolist()))
        self.pubpose.publish(PoseStamped(
            header=header,
            pose=Pose_from_Rp(Rd,pd)))
        self.pubtwist.publish(TwistStamped(
            header=header,
            twist=Twist_from_vw(vd,wd)))
        self.tfbroad.sendTransform(TransformStamped(
            header=header,
            child_frame_id='desired',
            transform=Transform_from_Rp(Rd,pd)))


        # publish the ball to rviz
        marker = Marker()
        marker.header = header
        marker.ns = 'ball'
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position = Point_from_p(self.pball)
        marker.pose.orientation.w = 1.0
        marker.scale = Vector3(x=2*self.rball, y=2*self.rball, z=2*self.rball)
        marker.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        self.pubball.publish(marker)


#
#  Main Code
#
def main(args=None):
    # Initialize ROS.
    rclpy.init(args=args)

    # Create a future object to signal when the trajectory ends.
    future = Future()

    # Initialize the trajectory generator node.
    trajectory = TrajectoryNode('trajectory', future)

    # Spin, meaning keep running (taking care of the timer callbacks
    # and message passing), until interrupted or the trajectory is
    # complete (as signaled by the future object).
    rclpy.spin_until_future_complete(trajectory, future)

    # Report the reason for shutting down.
    if future.done():
        trajectory.get_logger().info("Stopping: " + future.result())
    else:
        trajectory.get_logger().info("Stopping: Interrupted")

    # Shutdown the node and ROS.
    trajectory.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
