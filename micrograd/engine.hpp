#pragma once
#include <cmath>
#include <functional>
#include <memory>
#include <ostream>
#include <string>
#include <unordered_set>
#include <vector>


struct ValueImpl{
    double data;
    double grad = 0.0;
    std::string label;

    std::vector<std::shared_ptr<ValueImpl>> _prev;
    std::string _op;
    std::function<void()> _backward = [] {};
};

class Value{
public:
    Value(double data, const std::string& label = "") : impl(std::make_shared<ValueImpl>()){
        impl->data = data;
        impl->label = label;
    }

    double& data() const { return impl->data;}
    double& grad() const { return impl->grad;}
    std::string& label() const { return impl->label; }
    ValueImpl* get() const { return impl.get(); }

    friend Value operator+(const Value& a, const Value& b){
        Value out(a.data() +  b.data(), {a, b}, "+");
        out.impl->_backward = [a = a.get(), b = b.get(), out = out.get()] {
            a->grad += out->grad;
            b->grad += out->grad;
        };

        return out;
    }

    friend Value operator*(const Value& a, const Value& b){
        Value out(a.data() * b.data(), {a, b}, "*");
        out.impl->_backward = [a = a.get(), b = b.get(), out = out.get()]{
            a->grad += b->data * out->grad;
            b->grad += a->data * out->grad;
        };
        return out;
    }

    Value pow(double n) const {
        Value out(std::pow(data(), n), {*this}, "pow");
        out.impl->_backward = [a = get(), n, out = out.get()]{
            a->grad += n * std::pow(a->data, n - 1) * out->grad;
        };
        return out;
    }

    Value exp() const {
        Value out(std::exp(data()), {*this}, "exp");
        out.impl->_backward = [a = get(), out = out.get()]{
            a->grad += out->data * out->grad;
        };
        return out;
    }

    Value tanh() const {
        Value out(std::tanh(data()), {*this}, "tanh");
        out.impl->_backward = [a = get(), out = out.get()]{
            a->grad += (1 - out->data * out->data) * out->grad;
        };
        return out;
    }

    Value relu() const {
        Value out(data() > 0 ? data() : 0.0, {*this}, "ReLU");
        out.impl->_backward = [a = get(), out = out.get()]{
            a->grad += (out->data > 0) * out->grad;
        };
        return out;
    }

    friend Value operator-(const Value& a) {return a * -1;}
    friend Value operator-(const Value& a, const Value& b) { return a + (-b);}
    friend Value operator/(const Value& a, const Value& b) {return a * b.pow(-1);}
    Value& operator += (const Value& other) {return *this = *this + other;}


    void backward() const{
        std::vector<ValueImpl*> topo;
        std::unordered_set<ValueImpl*> visited;
        std::function<void(ValueImpl*)> build_topo = [&](ValueImpl* v){
            if(!visited.insert(v).second) return;
            for(auto& child : v->_prev) build_topo(child.get());
            topo.push_back(v);
        };
        build_topo(get());

        grad() = 1.0;
        for(auto v = topo.rbegin(); v != topo.rend(); ++v) (*v)->_backward();
    }

    friend std::ostream& operator<<(std::ostream& os, const Value& v){
        return os << "Value(data=" << v.data() << ", grad=" << v.grad() << ")";
    }

private:
    std::shared_ptr<ValueImpl> impl;

    Value(double data, const std::vector<Value>& children, const std::string& op) : Value(data){
        for(auto& child : children) impl->_prev.push_back(child.impl);
        impl->_op = op;
    }
};