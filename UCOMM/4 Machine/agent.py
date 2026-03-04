from lrp import Linear_Reward_Penalty as LRP
import numpy as np

class Agent(object):
    '''An underwater mobile-agent.'''

    def __init__(self, precision, depth, sway, channel_depth, channel_sway):
        '''Create a new mobile-agent with precision as a multiplier for
           channel_depth, and the depth as it's starting location.'''
        self.precision = precision  # The precision of the movement.
        self.depth = depth  # The current depth, or starting depth.
        self.sway = sway
        self.channel_depth = channel_depth  # The depth of the channel.
        self.channel_sway = channel_sway
        self.depth_action = np.random.randint(2) * 2 # The default action is NOT Idle.
        self.sway_action = np.random.randint(2) * 2   # The default action is NOT Idle.
        self.last_action = "INIT"   # Label for for writing to file
        self.lastLRP = "NULL"
        self.depth_lrp = LRP(3)
        self.sway_lrp = LRP(3)   # Use 2 3-action LRP's to determine direction in the vertical (depth) and horizontal (sway).
                                 # action 0 is dive/port, action 1 is do-nothing, action 2 is surface/starboard,
        self.switching_lrp = LRP(2)   # a 2 action LRP to learn when to switch to either learner
        
        self.current_to = -1  # Initially the worst possible timeout.
        self.best_to = -1  # Best timeout is the shortest timeout.
        self.best_sway_to = -1
        self.best_depth_to = -1
        self.last_sway_to = -1    # tracking timeout in each of the dimensions of freedom 
        self.last_depth_to = -1   # tracking timeout in each of the dimensions of freedom
        self.dimension_state = True  #interanally tracking which dimension the agent will be moving in
        # best_to and current_to are probabilities on [0,1].
    def teleport(self, depth, sway):
        self.sway = sway
        self.depth = depth

    def teleport_reset(self, depth, sway):
        self.sway = sway
        self.depth = depth
        self.depth_action = np.random.randint(2) * 2 
        self.sway_action = np.random.randint(2) * 2 

    def move(self):
        '''Move the mobile-agent based on the action chosen by the LRP LA.
           This movement depends on the precision and channel depth.'''
           
        #print(self.action)
        #We are considering the action of dive or 
        if(self.dimension_state):
            if self.depth_action == 0:
                # DIVE
                self.dive()
            elif self.depth_action == 2:
                # SURFACE
                self.surface()
            else:
                self.last_action = "DEPTH IDLE"
                # In this case we have chosen to do nothing. This conserves
                # energy in the mobile-agent by not forcing it to move at all.
                # typically this is for action == 1
                pass
        else:
            if self.sway_action == 0:
                # PORT
                self.port()
            elif self.sway_action == 2:
                # STARBOARD
                self.starboard()
            else:
                self.last_action = "SWAY IDLE"
                # In this case we have chosen to do nothing. This conserves
                # energy in the mobile-agent by not forcing it to move at all.
                # typically this is for action == 1
                pass
        

    def move_function(self):
        '''There are lots of optimization possibilities here. For
           now we will consider only a unimodal probability dist
           and linear movement function.'''
        return 1  # self.precision

    def dive(self):
        '''This method uses the precision and channel depth to move an
           increment towards the seabed.'''
        interval = self.move_function()
        # Only move if it is possible.
        self.last_action = "DIVE"
        if(self.depth + interval <= self.channel_depth):
            self.depth += interval
        # else:
        #     self.lrp.do_penalty(self.action)

    def port(self):
        '''This method uses the precision and channel depth to move an
           increment towards the seabed.'''
        interval = self.move_function()
        # Only move if it is possible.
        self.last_action = "PORT"
        if(self.sway - interval >= 0):
            self.sway -= interval
        # else:
        #     self.lrp.do_penalty(self.action)

    def starboard(self):
        '''This method uses the precision and channel depth to move an
           increment towards the seabed.'''
        interval = self.move_function()
        # Only move if it is possible.
        self.last_action = "STARBOARD"
        if(self.sway + interval <= self.channel_sway):
            self.sway += interval
        # else:
        #     self.lrp.do_penalty(self.action)


    def surface(self):
        '''This method uses the precision and channel depth to move an
           increment towards the sea surface.'''
        interval = self.move_function()
        # Only move if it is possible.
        self.last_action = "SURFACE"
        if(self.depth - interval >= 0):
            self.depth -= interval
        # else:
        #     self.lrp.do_penalty(self.action)
    def send2D(self):
        '''This function will send the 2 coordinates of the the agent to the environment
           which will compute if a timeout has occurred and use the receive method to
           update the action of the LA.'''
        vec = [self.depth, self.sway]
        #print(vec)
        return (vec)

    def send(self):
        '''This function will send the depth to the environment, which will
           compute if a timeout has occurred and use the receive method to
           update the action of the LA.'''
        return (self.depth * self.precision)

    def receive(self, response):
        '''This method will simulate a test message through the environment.
           The mobile-agent, upon receiving a message, will determine it's
           next action. Here we make some assumptions about timeouts in the
           environment. This will be simulated through the use of a random
           number and the probability for the current depth of the
           mobile-agent.'''
        self.current_to = response 
        # next_dim = self.switching_lrp.next_action()  
        #we're going to ignore the switching LRP and try to force some randomness

        # There is an important esoteric feature in this if statement.
        # Notice that the LA will reward up to two actions for the same result.
        # If the curreent best is equal to the absolute best both the
        # do-nothing and last rewarded action could be rewarded here. This is
        # intended by design, since the change in depth must be over estimated
        # before it can truly be found.
        
        #print("current timeout: ",self.current_to ," Best Timeout " , self.best_to)
        # same_action = self.last_action == self.action

        ##in the case of switching dimension we reset the PDF for the new dimensions LRP
        #if(self.dimension_state != next_dim):
        #    self.dimension_state = next_dim
        #    if(self.dimension_state):
        #        self.depth_lrp.reset_actions()
        #    else:
        #        self.sway_lrp.reset_actions()
        self.dimension_state = np.random.randint(2)
        if(self.dimension_state):
            worse = self.current_to < self.last_depth_to
            if(worse):
            # This is the condition where the mobile-agent must tell the LRP
            # LA that a penalty is to be delivered.                
               # print("PENALTY ON DEPTH ACTION ", self.depth_action)
                self.lastLRP = "PENALTY"
                self.last_depth_to = self.current_to 
                self.depth_lrp.do_penalty(self.depth_action)
                #self.switching_lrp.do_penalty(self.dimension_state)  #penalize using this agents movement action
            else:
                # Tell the LA that a reward is to be delivered.
                # This is the best value ever observed.
                #print("REWARD ON DEPTH ACTION ", self.depth_action)
                self.lastLRP = "REWARD"
                self.best_depth_to = self.current_to
                self.last_depth_to = self.current_to
                #self.switching_lrp.do_reward(self.dimension_state)  #reward using this agents movement action
                self.depth_lrp.do_reward(self.depth_action)

        else:
            worse = self.current_to < self.last_sway_to
            if(worse):
                # This is the condition where the mobile-agent must tell the LRP
                # LA that a penalty is to be delivered.                
                #print("PENALTY ON SWAY ACTION ", self.sway_action)
                self.lastLRP = "PENALTY"
                self.last_sway_to = self.current_to
                #self.switching_lrp.do_penalty(self.dimension_state)  #penalize using this agents movement action
                self.sway_lrp.do_penalty(self.sway_action)
            else:
                # Tell the LA that a reward is to be delivered.
                # This is the best value ever observed.
                #print("REWARD ON SWAY ACTION ", self.sway_action)
                self.lastLRP = "REWARD"
                self.best_sway_to = self.current_to
                self.last_sway_to = self.current_to
                #self.switching_lrp.do_reward(self.dimension_state)  #reward using this agents movement action
                self.sway_lrp.do_reward(self.sway_action)

        if(self.current_to > self.best_to):
            self.best_to = self.current_to
        
        #Apply some nominal decay to the memory of "best" such that we don't find the true environment gets worse and the learners thrash
        #self.best_to *= 0.9999
        #self.best_depth_to *= 0.9999
        #self.best_sway_to *= 0.9999

    def next_action(self):
        '''encapsulates the LRP next_action function.'''
        if(self.dimension_state):
            self.depth_action = self.depth_lrp.next_action()
        else:
            self.sway_action = self.sway_lrp.next_action()
