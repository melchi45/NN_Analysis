//****************************************************************************
//  File Name	: GenSteepness.h
//	Purpose		: Generic network with adaptive-steepness nodes
//  Creator		: Young ho Kim<melchi45@gmail.com>
//				  MFC Forum <https://mfcforum.blogspot.kr/>
//
//  Same role as Generic_BackProp: the node and link classes are template
//  parameters, e.g.
//    Generic_Steepness<Input_Node, Steepness_Hidden_Node,
//                      Steepness_Output_Node, Epoch_BP_Link> net(lr, mt, beta, 3, nodes);
//
//  Port notes (2026): fixed the VC6-only constructs (loop variables used
//  outside their for statement, unqualified ifstream) and the constructor
//  whose definition had its parameters in a different order than the
//  declaration.
//****************************************************************************
#pragma once

#ifndef _GEN_STEEPNESS_H_
#define _GEN_STEEPNESS_H_

#include <fstream>
#include <stdarg.h>

#include "Common.h"
#include "Steepness.h"

template <class INPUT_NODE, class HIDDEN_NODE, class OUTPUT_NODE, class LINK>
class Generic_Steepness : public Steepness_Network
{
public:
	Generic_Steepness(double lr, double mt, double b, int layers, int nodes[]);
	explicit Generic_Steepness(char *filename);

	virtual void Create_Network(void);

	char *Get_Name(void)
	{
		static char name[] = "Generic_Steepness_Network";
		return name;
	}
};

template <class INPUT_NODE, class HIDDEN_NODE, class OUTPUT_NODE, class LINK>
Generic_Steepness<INPUT_NODE, HIDDEN_NODE, OUTPUT_NODE, LINK>::Generic_Steepness(
	double lr, double mt, double b, int layers, int nodes[])
	: Steepness_Network()
{
	num_nodes = 0;
	num_links = 0;
	num_layers = layers;
	node_cnt = new int[layers];
	for (int i = 0; i < layers; i++)
	{
		node_cnt[i] = nodes[i];
		num_nodes += node_cnt[i];
		if (i > 0)
			num_links += node_cnt[i - 1] * node_cnt[i];  // links between layers
	}
	learning_rate = lr;
	momentum_term = mt;
	beta = b;
	// Called here (not from a base constructor) so that the virtual call
	// reaches this class.
	Create_Network();
}

template <class INPUT_NODE, class HIDDEN_NODE, class OUTPUT_NODE, class LINK>
Generic_Steepness<INPUT_NODE, HIDDEN_NODE, OUTPUT_NODE, LINK>::Generic_Steepness(char *filename)
	: Steepness_Network()
{
	std::ifstream infile(filename);
	Load(infile);  // Load_Nodes_Links() calls Create_Network() after reading the sizes
	infile.close();
}

template <class INPUT_NODE, class HIDDEN_NODE, class OUTPUT_NODE, class LINK>
void Generic_Steepness<INPUT_NODE, HIDDEN_NODE, OUTPUT_NODE, LINK>::Create_Network(void)
{
	node = new Base_Node *[num_nodes];
	link = new Base_Link *[num_links];

	int curr = 0;
	for (int i = 0; i < node_cnt[0]; i++)
		node[curr++] = new INPUT_NODE;

	first_hidden_node = curr;
	for (int i = 1; i < num_layers - 1; i++)
		for (int j = 0; j < node_cnt[i]; j++)
			node[curr++] = new HIDDEN_NODE(learning_rate, momentum_term, beta);

	first_output_node = curr;
	for (int i = 0; i < node_cnt[num_layers - 1]; i++)
		node[curr++] = new OUTPUT_NODE(learning_rate, momentum_term, beta);

	for (int i = 0; i < num_links; i++)
		link[i] = new LINK;

	curr = 0;
	int layer1 = 0, layer2 = first_hidden_node;
	for (int i = 0; i < num_layers - 1; i++)
	{
		for (int j = 0; j < node_cnt[i + 1]; j++)
			for (int k = 0; k < node_cnt[i]; k++)
				Connect(node[layer1 + k], node[layer2 + j], link[curr++]);
		layer1 = layer2;
		layer2 += node_cnt[i + 1];
	}
}

#endif
