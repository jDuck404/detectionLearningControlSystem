'''This module will contain one round of learning and updating for the
   mobile-agent. This will serve to separate concerns from the simulation
   and the mobile-agent implementation.'''
from agent import Agent
from senvironment import SEnvironment
import numpy as np
import helpers as h
import pandas as pd


class Experiment(object):

    def __init__(self, depth, sway, channel_depth, channel_sway, p_vector, precision=1,
                 isNS=False):
        self.agent = Agent(precision, depth, sway, channel_depth, channel_sway)
        self.records = pd.DataFrame()
        self.max = 1000
        self.start = 0
        if(not isNS):
            self.environment = SEnvironment(p_vector)
            self.dist_est = np.zeros((int(len(p_vector)), int(len(p_vector[0]))))
            self.learned_best = np.zeros((int(len(p_vector)), int(len(p_vector[0]))))
            self.action1D_p = np.zeros(self.max - self.start)
            self.action0D_p = np.zeros(self.max - self.start)
            self.action2D_p = np.zeros(self.max - self.start)
            self.action1S_p = np.zeros(self.max - self.start)
            self.action0S_p = np.zeros(self.max - self.start)
            self.action2S_p = np.zeros(self.max - self.start)
        else:
            self.environment = [SEnvironment(p_vector[0]),
                                SEnvironment(p_vector[1])]
            self.dist_est = np.zeros(int(len(p_vector) / precision), int(len(p_vector[0]) / precision))
            self.learned_best = np.zeros(int(len(p_vector) / precision), int(len(p_vector[0]) / precision))
            self.action1D_p = [np.zeros(self.max - self.start), np.zeros(self.max - self.start)]
            self.action0D_p = [np.zeros(self.max - self.start), np.zeros(self.max - self.start)]
            self.action2D_p = [np.zeros(self.max - self.start), np.zeros(self.max - self.start)]
            self.action1S_p = [np.zeros(self.max - self.start), np.zeros(self.max - self.start)]
            self.action0S_p = [np.zeros(self.max - self.start), np.zeros(self.max - self.start)]
            self.action2S_p = [np.zeros(self.max - self.start), np.zeros(self.max - self.start)]
        
        #print(self.environment)
        #print(self.dist_est)

        # The learned best depth is the index. Stored in the index is the
        # confidence that the index is the best.
        # I need a metric to attest to the increase rate of entering the do-
        # nothing state. To achieve this, I will append the probability of
        # choosing this action as I approach the end of the ensemble. In this
        # way we can see that the ergodic LA will tend towards this action as
        # it encounters the maximum.

    def evaluate(self, dim_switch):
        self.agent.move(dim_switch)
        self.agent.receive(self.environment.response(self.agent.send()), dim_switch)
        self.agent.next_action(dim_switch)

    def evaluate_ns(self, env_index, dim_switch):
        self.agent.move(dim_switch)
        self.agent.receive(
            self.environment[env_index].response(
                self.agent.send()), dim_switch)
        self.agent.next_action(dim_switch)

    def evaluate2D(self, dim_switch):
        self.agent.move(dim_switch)
        self.agent.receive(self.environment.response2D(self.agent.send2D()), dim_switch)
        self.agent.next_action(dim_switch)

    def evaluate2D_ns(self, env_index, dim_switch):
        self.agent.move(dim_switch)
        self.agent.receive(
            self.environment[env_index].response2D(
                self.agent.send2D()), dim_switch)
        self.agent.next_action(dim_switch)

    def ensemble_evaluation(self, number_iterations):
        for i in range(number_iterations):
            count = 0
            data_counter = 0
            self.agent.lrp.reset_actions()
            # print(self.agent.depth)
            while(count < self.max):  # and count < 1000000
                if(count >= self.start):
                    # print("count is: " + str(count) +
                    #       ", p = " + str(self.agent.lrp.p))
                    # time.sleep(1)
                    self.action1_p[data_counter] += self.agent.lrp.p[1]
                    self.action0_p[data_counter] += self.agent.lrp.p[0]
                    self.action2_p[data_counter] += self.agent.lrp.p[2]
                    self.action3_p[data_counter] += self.agent.lrp.p[3]
                    self.action4_p[data_counter] += self.agent.lrp.p[4]
                    self.dist_est[self.agent.depth - 1] += 1
                    data_counter += 1
                self.evaluate(h.isEven(count))
                count += 1
                d = pd.DataFrame({'AgentID':[i], 'AgentSway' : [self.agent.sway], 'AgentDepth' : [self.agent.depth], 'Iteration':[count], 'Action':[self.agent.last_action]})
                self.records = pd.concat([self.records, d])
                # if(max(self.agent.lrp.p) > 0.90):
                if(max(self.agent.lrp.p) > 0.98 and
                   count == self.max - 1):
                    # print("BOOOM DONE!!")
                    # print("************************************")
                    self.learned_best[self.agent.depth - 1] += 1
                    # break
            # self.action1_p = self.action1_p / (count - self.start)
            self.learned_best = self.learned_best / number_iterations
            self.dist_est = self.dist_est
            self.action1_p = self.action1_p / number_iterations
            self.action0_p = self.action0_p / number_iterations
            self.action2_p = self.action2_p / number_iterations
            self.action3_p = self.action3_p / number_iterations
            self.action4_p = self.action4_p / number_iterations

    def ensemble_evaluation_ns(self, number_iterations):
        for k in range(len(self.environment)):
            for i in range(number_iterations):
                count = 0
                data_counter = 0
                self.agent.lrp.reset_actions()
                # print(self.agent.depth)
                while(count < self.max):  # and count < 1000000
                    if(count >= self.start):
                        # print("count is: " + str(count) +
                        #       ", p = " + str(self.agent.lrp.p))
                        # time.sleep(1)
                        self.action1_p[k][data_counter] += self.agent.lrp.p[1]
                        self.action0_p[k][data_counter] += self.agent.lrp.p[0]
                        self.action2_p[k][data_counter] += self.agent.lrp.p[2]
                        self.action3_p[k][data_counter] += self.agent.lrp.p[3]
                        self.action4_p[k][data_counter] += self.agent.lrp.p[4]
                        self.dist_est[self.agent.depth - 1] += 1
                        data_counter += 1
                    self.evaluate_ns(k, h.isEven(count))
                    count += 1
                    # if(max(self.agent.lrp.p) > 0.90):
                    if(max(self.agent.lrp.p) > 0.98 and
                       count == self.max - 1):
                        # print("BOOOM DONE!!")
                        # print("************************************")
                        self.learned_best[self.agent.depth - 1] += 1
                        # break
                # self.action1_p = self.action1_p / (count - self.start)
                self.learned_best = self.learned_best / number_iterations
                self.dist_est = self.dist_est
            self.action1_p[k] = self.action1_p[k] / (number_iterations)
            self.action0_p[k] = self.action0_p[k] / (number_iterations)
            self.action2_p[k] = self.action2_p[k] / (number_iterations)
            self.action3_p[k] = self.action3_p[k] / (number_iterations)
            self.action4_p[k] = self.action4_p[k] / (number_iterations)

    def ensemble_evaluation2D(self, number_iterations):
        for i in range(number_iterations):
            count = 0
            data_counter = 0
            self.agent.depth_lrp.reset_actions()
            self.agent.sway_lrp.reset_actions()
            # print(self.agent.depth)
            while(count < self.max):  # and count < 1000000
                if(count >= self.start):
                    # print("count is: " + str(count) +
                    #       ", p = " + str(self.agent.lrp.p))
                    # time.sleep(1)
                    self.action1S_p[data_counter] += self.agent.sway_lrp.p[1]
                    self.action0S_p[data_counter] += self.agent.sway_lrp.p[0]
                    self.action2S_p[data_counter] += self.agent.sway_lrp.p[2]
                    self.action1D_p[data_counter] += self.agent.depth_lrp.p[1]
                    self.action0D_p[data_counter] += self.agent.depth_lrp.p[0]
                    self.action2D_p[data_counter] += self.agent.depth_lrp.p[2]

                    self.dist_est[self.agent.depth - 1, self.agent.sway - 1] += 1
                    data_counter += 1
                self.evaluate2D(h.isEven(count))
                count += 1
                # if(max(self.agent.lrp.p) > 0.90):
                if(max(self.agent.sway_lrp.p) > 0.98 and
                    max(self.agent.depth_lrp.p) > 0.98 and
                    count == self.max - 1):
                    # print("BOOOM DONE!!")
                    # print("************************************")
                    self.learned_best[self.agent.depth - 1, self.agent.sway - 1] += 1
                    # break
                d = pd.DataFrame({'AgentID':[i], 'AgentSway' : [self.agent.sway], 'AgentDepth' : [self.agent.depth], 'Iteration':[count], 'Action':[self.agent.last_action]})
                self.records = pd.concat([self.records, d],ignore_index=True)
            # self.action1_p = self.action1_p / (count - self.start)
            self.learned_best = self.learned_best / number_iterations
            self.dist_est = self.dist_est
            self.action1S_p = self.action1S_p / number_iterations
            self.action0S_p = self.action0S_p / number_iterations
            self.action2S_p = self.action2S_p / number_iterations
            self.action1D_p = self.action1D_p / number_iterations
            self.action0D_p = self.action0D_p / number_iterations
            self.action2D_p = self.action2D_p / number_iterations

    def ensemble_evaluation2D_ns(self, number_iterations):
        for k in range(len(self.environment)):
            for i in range(number_iterations):
                count = 0
                data_counter = 0
                self.agent.lrp.reset_actions()
                # print(self.agent.depth)
                while(count < self.max):  # and count < 1000000
                    if(count >= self.start):
                        # print("count is: " + str(count) +
                        #       ", p = " + str(self.agent.lrp.p))
                        # time.sleep(1)
                        self.action1_p[k][data_counter] += self.agent.lrp.p[1]
                        self.action0_p[k][data_counter] += self.agent.lrp.p[0]
                        self.action2_p[k][data_counter] += self.agent.lrp.p[2]
                        self.action3_p[k][data_counter] += self.agent.lrp.p[3]
                        self.action4_p[k][data_counter] += self.agent.lrp.p[4]
                        self.dist_est[self.agent.depth - 1, self.agent.sway - 1] += 1
                        data_counter += 1
                    self.evaluate_ns2D(k, h.isEven(count))
                    count += 1
                    # if(max(self.agent.lrp.p) > 0.90):
                    if(max(self.agent.lrp.p) > 0.98 and
                       count == self.max - 1):
                        # print("BOOOM DONE!!")
                        # print("************************************")
                        self.learned_best[self.agent.depth - 1, self.agent.sway - 1] += 1
                        # break
                # self.action1_p = self.action1_p / (count - self.start)
                self.learned_best = self.learned_best / number_iterations
                self.dist_est = self.dist_est
            self.action1_p[k] = self.action1_p[k] / (number_iterations)
            self.action0_p[k] = self.action0_p[k] / (number_iterations)
            self.action2_p[k] = self.action2_p[k] / (number_iterations)
            self.action3_p[k] = self.action3_p[k] / (number_iterations)
            self.action4_p[k] = self.action4_p[k] / (number_iterations)
