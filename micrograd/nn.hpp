#pragma once
#include <random>
#include <vector>

#include "engine.hpp"


inline double uniform(){
    static std::mt19937 gen(1337);
    return std::uniform_real_distribution<double>(-1.0, 1.0)(gen);
}

class Module{
public:
    virtual ~Module() = default;
    virtual std::vector<Value> parameters() const = 0;

    void zero_grad(){
        for(auto& p : parameters()) p.grad() = 0.0;
    }
};

class Neuron : public Module{
public:
    Neuron(int nin, bool nonlin = true) : b(0.0), nonlin(nonlin){
        for(int i = 0; i < nin; i++) w.push_back(Value(uniform()));
    }

    Value operator()(const std::vector<Value>& x) const{
        Value act = b;
        for(size_t i = 0; i < w.size(); i++) act += w[i] * x[i];
        return nonlin ? act.relu() : act;
    }

    std::vector<Value> parameters() const override{
        std::vector<Value> params = w;
        params.push_back(b);
        return params;
    }


private:
    std::vector<Value> w;
    Value b;
    bool nonlin;
};

class Layer : public Module{
public:
    Layer(int nin, int nout, bool nonline = true){
        for(int i = 0; i < nout; i++) neurons.push_back(Neuron(nin, nonlin));
    }

    std::vector<Value> operator()(const std::vector<Value>& x) const{
        std::vector<Value> out;
        for(auto& n : neurons) out.push_back(n(x));
        return out;
    }

    std::vector<Value> parameters() const override{
        std::vector<Value> params;
        for(auto& n : neurons){
            for (auto& p : n.parameters()) params.push_back(p);
        }
        return params;
    }

private:
    std::vector<Neuron> neurons;
};

class MLP : public Module{
public:
    MLP(int nin, const std::vector<int>& nouts){
        for(size_t i = 0; i < nouts.size(); i++){
            bool is_last = (i == nouts.size() - 1);
            layers.push_back(Layer(nin, nouts[i], !is_last));
            nin = nouts[i];
        }
    }

    std::vector<Value> operator()(std::vector<Value> x) const {
        for(auto& layer : layers) x = layer(x);
        return x;
    }

    std::vector<Value> parameters() const override{
        std::vector<Value> params;
        for(auto& layer : layers) for(auto& p : layer.parameters()) params.push_back(p);
        return params;
    }

private:
    std::vector<Layer> layers;
};