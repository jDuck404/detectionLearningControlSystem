'''Underwater Link Finding simulation with a unimodal distribution.'''
import csv 
from experiment import Experiment
from random import uniform as u
import numpy as np
# First, we must read in the probability vector.
f = open('new_file.csv', 'r')
p_vec = []
reader = csv.reader(f)
for row in reader:
    p_vec.append(row)
p_vec.pop()
###
#f = open('otherNormalVector.csv', 'r')
#p_vec2 = []
#reader = csv.reader(f)
#for row in reader:
#    p_vec2.append(float(row[0]))
#p_vec2.pop()
#p_vec = [p_vec, p_vec2]

randoD = int(u(0, len(p_vec)))
randoS = int(u(0, len(p_vec[0])))
# This will be the initial depth of the mobile-agent.
# Create a new experiment with a randomly seeded depth for the agent and
# precision of 1m, max depth of 70m.
experiment = Experiment(randoD, randoS, len(p_vec), len(p_vec[0]), p_vec, 1)


experiment.ensemble_evaluation2D(25)
print("********************************************************************")
experiment.records.to_csv('Agent paths.csv', index =True)
a = np.array(experiment.learned_best)
b = np.array(p_vec)
print("The location for best reception is: " +
      str(np.where(a == a.max())))
print("the confidence of the learned best depth is: " +
      str(np.amax(experiment.learned_best)))
print("The maximums of the environment vector are at indices: " +
      str(np.argmax(b, axis = 0)) + str(np.argmax(b, axis = 1)))
# print("the max of the actual probability vector is: " + str(max(p_vec)))

# Write to a file to send to matlab.

# with open('learnedBest.csv', 'w') as csvfile:
#     w = csv.writer(csvfile, dialect='excel')
#     for i in range(len(experiment.learned_best)):
#         w.writerow(str(experiment.learned_best[i]))
w = open('learnedBest.csv', 'w')
for i in range(len(experiment.learned_best) - 1):
    w.write(str(experiment.learned_best[i]) + '\n')
w.write(str(experiment.learned_best[len(experiment.learned_best) - 1]))
w.close()

w = open('learnedDist.csv', 'w')
for i in range(len(experiment.dist_est) - 1):
    w.write(str(experiment.dist_est[i]) + '\n')
w.write(str(experiment.dist_est[len(experiment.dist_est) - 1]))
w.close()

w = open('SwayAction1Probability.csv', 'w')
for i in range(len(experiment.action1S_p) - 1):
    w.write(str(experiment.action1S_p[i]) + '\n')
w.write(str(experiment.action1S_p[len(experiment.action1S_p) - 1]))
w.close()
w = open('SwayAction0Probability.csv', 'w')
for i in range(len(experiment.action0S_p) - 1):
    w.write(str(experiment.action0S_p[i]) + '\n')
w.write(str(experiment.action0S_p[len(experiment.action0S_p) - 1]))
w.close()
w = open('SwayAction2Probability.csv', 'w')
for i in range(len(experiment.action2S_p) - 1):
    w.write(str(experiment.action2S_p[i]) + '\n')
w.write(str(experiment.action2S_p[len(experiment.action2S_p) - 1]))
w.close()
w = open('DepthAction1Probability.csv', 'w')
for i in range(len(experiment.action1D_p) - 1):
    w.write(str(experiment.action1D_p[i]) + '\n')
w.write(str(experiment.action1D_p[len(experiment.action1D_p) - 1]))
w.close()
w = open('SepthAction0Probability.csv', 'w')
for i in range(len(experiment.action0D_p) - 1):
    w.write(str(experiment.action0D_p[i]) + '\n')
w.write(str(experiment.action0D_p[len(experiment.action0D_p) - 1]))
w.close()
w = open('DepthAction2Probability.csv', 'w')
for i in range(len(experiment.action2D_p) - 1):
    w.write(str(experiment.action2D_p[i]) + '\n')
w.write(str(experiment.action2D_p[len(experiment.action2D_p) - 1]))
w.close()
print("Simulation complete!")

#w = open('Action1Probability.csv', 'w')
#for k in range(2):
#    for i in range(len(experiment.action1_p[k]) - 1):
#        w.write(str(experiment.action1_p[k][i]) + '\n')
#    w.write(str(experiment.action1_p[k][len(experiment.action1_p[k]) - 1]))
#w.close()
#w = open('Action0Probability.csv', 'w')
#for k in range(2):
#    for i in range(len(experiment.action0_p[k]) - 1):
#        w.write(str(experiment.action0_p[k][i]) + '\n')
#    w.write(str(experiment.action0_p[k][len(experiment.action0_p[k]) - 1]))
#w.close()
#w = open('Action2Probability.csv', 'w')
#for k in range(2):
#    for i in range(len(experiment.action2_p[k]) - 1):
#        w.write(str(experiment.action2_p[k][i]) + '\n')
#    w.write(str(experiment.action2_p[k][len(experiment.action2_p[k]) - 1]))
#w.close()
#w = open('Action3Probability.csv', 'w')
#for k in range(2):
#    for i in range(len(experiment.action3_p[k]) - 1):
#        w.write(str(experiment.action3_p[k][i]) + '\n')
#    w.write(str(experiment.action3_p[k][len(experiment.action3_p[k]) - 1]))
#w.close()
#w = open('Action4Probability.csv', 'w')
#for k in range(2):
#    for i in range(len(experiment.action4_p[k]) - 1):
#        w.write(str(experiment.action4_p[k][i]) + '\n')
#    w.write(str(experiment.action4_p[k][len(experiment.action4_p[k]) - 1]))
#w.close()
#print("Simulation complete!")
