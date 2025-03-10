# CNOT Minimal Circuit Synthesis: A Reinforcement Learning Approach

This repository has been created to store the code presented in the paper <i> CNOT Minimal Circuit Synthesis: A Reinforcement Learning Approach </i>.

The problem we deal with is the CNOT minimal circuit synthesis, that can also be found as linear reversbile synthesis. 

Assume you are given a quantum circuit consisting of CNOT gates solely. Since such gate is a multi-qubit one, you do not want such circuit to apply too many operations. 
CNOT minimal circuit synthesis is the task of synthesizing an equivalent CNOT circuits that uses the minimum number of gates. 

The complexity of this problem is yet to be fully characterized. 

In our paper we approached the problem by means of Reinforcement Learning.

When downloading the project, remember to unzip the data archive and put it 'at the same level' as the directories model and src. 

To run both Patel-Markov-Hayes algorithm and our RL model on the input data, the reader must run the Main.ipynb file. 

Once this step has been completed, the two Tables contained in the paper can be generated using the table.ipynb file. 

For what concerns the images, avg_plotter.ipynb and violin_plotter.ipynb generate Figure 2 and 3, respectively. 


To conclude, the RL agent can be trained using the file src/train.py. 