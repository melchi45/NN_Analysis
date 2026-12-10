//****************************************************************************
//  File Name	: Steepness.h
//	Purpose		: Back-propagation network with adaptive steepness (gain)
//  Creator		: Young ho Kim<melchi45@gmail.com>
//				  MFC Forum <https://mfcforum.blogspot.kr/>
//
//  Every hidden and output node uses a sigmoid with its own steepness beta:
//
//      a = f(z) = 1 / (1 + exp(-beta * z)),     z = sum_i w_i x_i
//      da/dz    = beta * a * (1 - a)
//      da/dbeta = z * a * (1 - a)
//
//  Error signal (stored in error[NODE_ERROR], same sign convention as
//  BP_Output_Node: delta = -dL/dz for L = 1/2 sum (t - a)^2):
//      output: delta = (t - a) * beta * a * (1 - a)
//      hidden: delta = (sum_k w_k delta_k) * beta * a * (1 - a)
//  Weight update (delta rule, momentum in the link): dw = lr * delta * x_i
//  Steepness update: dbeta = lr * delta * z / beta   (= -lr * dL/dbeta)
//
//  The steepness changes are accumulated and applied in Epoch(n) as their
//  average, like Epoch_BP_Link does for the weights.
//
//  Port notes (2026): the original VC6 version did not compile and could not
//  work as written (undefined BETA index outside the value arrays, a call
//  to Update_Beta() that Base_Link does not have, hidden nodes without a
//  steepness value, a transfer function that ignored beta, and per-link beta
//  values that were never used). This version keeps the class names and the
//  intent - learnable steepness per node - with a consistent derivation.
//****************************************************************************
#pragma once

#ifndef _STEEPNESS_H_
#define _STEEPNESS_H_

#include <math.h>

#include "Base.h"
#include "Common.h"
#include "BackProp.h"

// Value slots of a steepness node (NODE_VALUE 0, LEARNING_RATE 1 and
// MOMENTUM 2 are shared with the BP nodes).
#define STEEP_BETA 3      // steepness beta
#define STEEP_NET 4       // net input z of the last Run()
#define STEEP_BETA_ACC 5  // accumulated beta change of the current epoch
#define STEEP_VALUES 6

#define STEEP_MIN_BETA 0.05  // keep beta positive and away from zero

class Steepness_Node : public BP_Node
{
public:
	Steepness_Node(double lr, double mt, double beta);

	virtual void Run(int mode = 0);
	virtual void Learn(int mode = 0);
	virtual void Epoch(int code = 0);
	virtual char *Get_Name(void);

protected:
	// (t - a) for an output node, sum_k w_k delta_k for a hidden node
	virtual double Back_Error(void) = 0;
};

class Steepness_Output_Node : public Steepness_Node
{
public:
	Steepness_Output_Node(double lr, double mt, double beta) : Steepness_Node(lr, mt, beta) {}
	virtual char *Get_Name(void);
protected:
	virtual double Back_Error(void);
};

class Steepness_Hidden_Node : public Steepness_Node
{
public:
	Steepness_Hidden_Node(double lr, double mt, double beta) : Steepness_Node(lr, mt, beta) {}
	virtual char *Get_Name(void);
protected:
	virtual double Back_Error(void);
};

Steepness_Node::Steepness_Node(double lr, double mt, double beta) : BP_Node(STEEP_VALUES, 1)
{
	value[LEARNING_RATE] = lr;
	value[MOMENTUM] = mt;
	value[STEEP_BETA] = beta;
	value[STEEP_NET] = 0.0;
	value[STEEP_BETA_ACC] = 0.0;
	error[NODE_ERROR] = 0.0;
}

void Steepness_Node::Run(int mode)
{
	(void)mode;
	in_links.Reset_To_Head();
	double total = 0.0;
	const int cnt = in_links.Count();
	for (int i = 0; i < cnt; i++)
	{
		total += in_links.Curr()->Weighted_In_Value();
		in_links.Next();
	}
	value[STEEP_NET] = total;
	value[NODE_VALUE] = 1.0 / (1.0 + exp(-value[STEEP_BETA] * total));
}

void Steepness_Node::Learn(int mode)
{
	(void)mode;
	const double a = value[NODE_VALUE];
	const double beta = value[STEEP_BETA];
	const double delta = Back_Error() * beta * a * (1.0 - a);
	error[NODE_ERROR] = delta;  // read by the hidden layer below

	in_links.Reset_To_Head();
	const int cnt = in_links.Count();
	for (int i = 0; i < cnt; i++)
	{
		Base_Link *link = in_links.Curr();
		link->Update_Weight(value[LEARNING_RATE] * delta * link->In_Value());  // delta rule
		in_links.Next();
	}
	value[STEEP_BETA_ACC] += value[LEARNING_RATE] * delta * value[STEEP_NET] / beta;
}

void Steepness_Node::Epoch(int code)
{
	if (code > 0)
	{
		value[STEEP_BETA] += value[STEEP_BETA_ACC] / code;
		if (value[STEEP_BETA] < STEEP_MIN_BETA)
			value[STEEP_BETA] = STEEP_MIN_BETA;
	}
	value[STEEP_BETA_ACC] = 0.0;
}

char *Steepness_Node::Get_Name(void)
{
	static char name[] = "STEEPNESS_NODE";
	return name;
}

double Steepness_Output_Node::Back_Error(void)
{
	// Set_Error(pattern) stores the target in error[NODE_ERROR] before Learn()
	return error[NODE_ERROR] - value[NODE_VALUE];
}

char *Steepness_Output_Node::Get_Name(void)
{
	static char name[] = "STEEPNESS_OUTPUT_NODE";
	return name;
}

double Steepness_Hidden_Node::Back_Error(void)
{
	double total = 0.0;
	out_links.Reset_To_Head();
	const int cnt = out_links.Count();
	for (int i = 0; i < cnt; i++)
	{
		total += out_links.Curr()->Weighted_Out_Error();
		out_links.Next();
	}
	return total;
}

char *Steepness_Hidden_Node::Get_Name(void)
{
	static char name[] = "STEEPNESS_HIDDEN_NODE";
	return name;
}

// A BackProp_Network whose hidden and output nodes have a learnable
// steepness. Run(), Learn(), Save() and Load() are inherited unchanged; the
// steepness values are part of each node's value set, so they are saved.
class Steepness_Network : public BackProp_Network
{
protected:
	double beta;  // initial steepness of every node
public:
	Steepness_Network(void) : BackProp_Network(), beta(1.0) {}
	virtual char *Get_Name(void)
	{
		static char name[] = "STEEPNESS_NETWORK";
		return name;
	}
	// Steepness of node `id` of the given layer (1 = first hidden layer)
	double Get_Beta(int layer, int id)
	{
		int first = 0;
		for (int l = 0; l < layer; l++) first += node_cnt[l];
		return node[first + id]->Get_Value(STEEP_BETA);
	}
};

#endif
