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

# Grab the repulsion torque function
from hw7code.repulsion import repulsion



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

        self.qsec = np.radians(np.array([0, 0, 0, 120, 90, 0, -90]))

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
        self.ycontact = 0.4
        self.Tswing = 0.5
        self.rng = np.random.default_rng()

        # repulsion constant
        self.c = 0.8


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
        h0 = self.plaunch[2] - self.rball
        theta = self.rng.uniform(0.0, np.radians(60)) # launch angle
        psi   = self.rng.uniform(-np.radians(30), np.radians(30))     # sideways aim

        vh = self.vlaunch * np.cos(theta) # horizontal speed
        vz0 = self.vlaunch * np.sin(theta) # vertical speed
        w = np.sqrt(vz0**2 + 2*g*h0)

        self.v0 = np.array([vh*np.sin(psi), -vh*np.cos(psi), vz0])
        self.t1 = (vz0 + w) / g
        self.t2 = self.t1 + 2*self.e*w / g
        self.wbounce = w

    
    # Newton Raphson Loop -> returns joint angles and Jacobian at contact pose. If return none, out of reach.
    def solve_contact(self, pF, nF):
        q = self.q0.copy()
        # NR loop
        for i in range(100):
            p, R, Jv, Jw = self.chain.fkin(q)
            A = R[:, [0,2]].T 
            J = np.vstack((Jv, A @ Jw))
            e = np.concatenate((pF - p, A @ cross(R[:,1], nF)))

            if np.linalg.norm(e) < 1e-3 and i > 0:
                return q, J

            # dinv
            Jinv = J.T @ np.linalg.inv(J @ J.T + 0.1**2 * np.eye(5))
            q += Jinv @ e
        return None, None

    def plan_contact(self):
        best = None
        # fallback picks closest point in case the robot can't hit the ball
        fallback = None

        L = 0.4
        center = np.array([0.0, 0.0, 0.6])
        reach = 0.70

        y_vals = np.arange(0, 0.70, 0.05)

        for y in y_vals:
            T = (self.plaunch[1] - y) / (-self.v0[1])

            # if T < self.Tswing:
            #     continue

            pball, vF = self.ball_flight(T)

            r = pball - center
            dist = np.linalg.norm(r)

            # Project onto estimated reachable workspace
            pF = pball.copy()
            if dist > reach:
                pF = center + reach * r / dist

            # Check paddle clearance
            if pF[2] < self.rpaddle + 0.02:
                continue

            if pF[0] >= 0:
                nF = np.array([0.0, 1.0, 0.0])
            else:
                nF = np.array([0.0, -1.0, 0.0])

            q, J = self.solve_contact(pF, nF)

            if q is None:
                continue

            cond = np.linalg.cond(
                np.diag([1/L, 1/L, 1/L, 1, 1]) @ J
            )

            # discourages shots close to body if centered
            if abs(pF[0]) < 0.15:
                cond += 25 * (0.65 - pF[1])

            miss = np.linalg.norm(pF - pball)

            if miss < 1e-6:
                # Actual contact possible: minimize conditioning
                if best is None or cond < best[0]:
                    best = (cond, pF, T, nF)
            else:
                # Actual contact impossible: minimize miss distance
                if fallback is None or miss < fallback[0]:
                    fallback = (miss, cond, pF, T, nF)

        if best is not None:
            return best

        if fallback is not None:
            return fallback[1:]

        return None
        # best = None
        # fallback = None
        # L = 0.4
        # center = np.array([0.0, 0.0, 0.6])
        # reach = 0.70
        # y_vals = [0, 0.05, 0.10, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65]

        # for y in y_vals:
        #     T = (self.plaunch[1] - y) / (-self.v0[1])
        #     # has to be after first bounce and before second
        #     # if not (self.t1 < T < self.t2) or T < self.Tswing:
        #     #     continue

        #     pF, vF = self.ball_flight(T)

        #     # check inside arms reach and clear of floor
        #     if np.linalg.norm(pF - np.array([0.0, 0.0, 0.6])) > 0.68:
        #         continue
        #     if pF[2] < self.rpaddle + 0.02:
        #         continue

        #     if pF[0] >= 0:
        #         nF = np.array([0.0, 1.0, 0.0])
        #     else:
        #         nF = np.array([0.0, -1.0, 0.0])

        #     q, J = self.solve_contact(pF, nF)
        #     if q is None:
        #         continue
        #     cond = np.linalg.cond(np.diag([1/L, 1/L, 1/L, 1, 1]) @ J)
        #     if best is None or cond < best[0]:
        #         best = (cond, pF, T, nF)
        # return best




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
        plan = self.plan_contact()
        if plan is None:
            self.swing = False
            self.Tcontact = self.t2
            self.get_logger().info("Ball out of reach, not swinging ")
            # placeholder
        else:
            self.swing = True
            c, self.pF, self.Tcontact, self.nF = plan
            self.get_logger().info(f"cond number: {c:.2f}, contact y: {self.pF[1]:.3f}")
            self.n0 = self.R0[:, 1] # init y axis
            n = cross(self.n0, self.nF) # axis of rot between init -> final normal to paddle
            self.n_axis = n / np.linalg.norm(n) # normalized
            self.n_angle = acos(self.n0 @ self.nF) # how much angle rot needed from init -> final
        
        self.vF = np.array([0.0, 1.0, 0.25])

        # Follow-through position
        # self.pEnd = self.pF + 0.25 * self.vF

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

        # stop
        if self.t > 24.0:
            self.future.set_result("Trajectory has ended")
            return
        
        # Hitting the ball, then slowing the paddle down to zero, then returning to home
        if not self.swing:
            # out of reach: hold the home position - placeholder for out of reach
            qc, qcdot = self.q0.copy(), np.zeros(7)
            pd, Rd, Jv, Jw = self.chain.fkin(qc)
            nd = Rd[:,1]
            vd = np.zeros(3)
            wd = np.zeros(3)

        elif t < self.Tcontact:
            pd, vd = spline(t, self.Tcontact, self.p0, self.pF, np.zeros(3), self.vF)

            s, sdot = goto(t, self.Tcontact, 0.0, 1.0)
            # Rd = Rinter(self.R0, self.RF, s)
            # wd = winter(self.R0, self.RF, sdot)
            nd = Rotn(self.n_axis, s * self.n_angle) @ self.n0
            wd = self.n_axis * self.n_angle * sdot

        else:
            # Save joint configuration and velocity at transition
            if self.swing and not self.returning:
                self.qReturn = self.qc.copy()
                self.qdotReturn = self.qcdot.copy()
                self.returning = True

            qc, qcdot = spline(t - self.Tcontact, 1, self.qReturn, self.q0, self.qdotReturn, np.zeros(7))
            pd, Rd, Jv, Jw = self.chain.fkin(qc)
            nd = Rd[:,1]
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
            A = Rtip[:, [0,2]].T # 2x3
            J = np.vstack((Jv, A @ Jw))
            
            gamma = 0.03
            Jpinv = np.linalg.inv(J.T @ J + gamma**2 * np.eye(7)) @ J.T
            comb_vec = np.concatenate((vd + self.lamP * ePlast, A @ (wd + self.lamR * eRlast)))



            null_space = np.eye(J.shape[1]) - (np.linalg.pinv(J) @ J)
            qdot_sec = self.lamS * eSlast

            qcdot = (Jpinv @ comb_vec) + (null_space @ qdot_sec)

            # qcdot = (Jpinv @ comb_vec)

            # Integrate the joint position.
            qc = qclast + self.dt * qcdot

        # Compute the error (to be used next cycle).
        ptip, Rtip, Jv, Jw = self.chain.fkin(qc)
        self.errR = cross(Rtip[:,1], nd)
        self.errP = ep(pd, ptip)

        self.errS = np.zeros(7)

        if self.pF[0] > 0:
            self.errS[0] = np.deg2rad(-135) - qc[0]
        else:
            self.errS[0] = np.deg2rad(135) - qc[0]
        self.errS[1] = np.deg2rad(-45) - qc[1]
        self.errS[3] = np.deg2rad(90) - qc[3]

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

        n = Rtip[:,1] # vector normal to the tip (paddle)
        r = self.pball - pd # ball relative to paddle center
        dn = r @ n # how far the ball is from the paddle face - measured straight out
        dr = np.linalg.norm(r - dn * n) # how far from the middle of the paddle face the ball is - mesaured along the paddle
        vpad = vd + np.cross(wd, r) # paddle velo at the ball
        vn = (self.vball - vpad) @ n # velo of the ball relative to the paddle

        # allow forehands and backhands 
        sign = np.sign(self.dnprev)
        if (not self.hit) and (sign*dn < self.rball + self.hpaddle/2) and (dr < self.rpaddle) and (sign*vn < 0):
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
            pose=Pose_from_Rp(Rtip,pd)))
        self.pubtwist.publish(TwistStamped(
            header=header,
            twist=Twist_from_vw(vd,wd)))
        self.tfbroad.sendTransform(TransformStamped(
            header=header,
            child_frame_id='desired',
            transform=Transform_from_Rp(Rtip,pd)))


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
