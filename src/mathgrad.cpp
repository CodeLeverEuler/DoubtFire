#include<iostream>
#include<vector>
#include<functional>
#include<cmath>

/* FORWARD AUTOMATIC DIFFERENTIATION */
struct ForwardAD 
{
    double val;
    double grad = 0;
    ForwardAD(double v = 0, double g = 0): val(v) , grad(g) {}
/* Operator Overloading */
    ForwardAD operator+(const ForwardAD& other) const
    {
        return ForwardAD(val + other.val, grad + other.grad);
    }
    ForwardAD operator+(double num) const
    {
        return ForwardAD(val+num, grad);
    }
    friend ForwardAD operator+(double num, const ForwardAD& other)
    {
        return ForwardAD(other.val + num, other.grad);
    }
    ForwardAD operator-(const ForwardAD& other) const
    {
        return ForwardAD(val - other.val, grad - other.grad);
    }
    ForwardAD operator-(double num) const
    {
        return ForwardAD(val-num, grad);
    }
    friend ForwardAD operator-(double num, const ForwardAD& other)
    {
        return ForwardAD(num - other.val, -other.grad);
    }
    ForwardAD operator*(const ForwardAD& other) const
    {
        return ForwardAD(val * other.val, other.val * grad + val * other.grad);
    }
    ForwardAD operator*(double num) const
    {
        return ForwardAD(val * num, num * grad);
    }
    friend ForwardAD operator*(double num, const ForwardAD& other) 
    {
        return ForwardAD(other.val * num, num * other.grad);
    }
    ForwardAD operator/(const ForwardAD& other) const
    {
        return ForwardAD(val / other.val, grad / other.val - val * other.grad / (other.val*other.val) );
    }
    ForwardAD operator/(double num) const
    {
        return ForwardAD(val / num, grad / num);
    }
    friend ForwardAD operator/(double num, const ForwardAD& other)
    {
        return ForwardAD(num / other.val, -num*other.grad / (other.val*other.val));
    }
/* Function Overloading */
    ForwardAD pow(double exponent) const
    {
        if (val==0)
            return ForwardAD(std::pow(val,exponent),NAN);
        else
            return ForwardAD(std::pow(val,exponent), exponent * std::pow(val,exponent-1) * grad);
    }
    ForwardAD sin() const
    {
        return ForwardAD(std::sin(val), std::cos(val) * grad);
    }
    ForwardAD cos() const
    {
        return ForwardAD(std::cos(val), -std::sin(val) * grad);
    }
    ForwardAD tan() const
    {
        return ForwardAD(std::tan(val),1/(std::cos(val) * std::cos(val)) * grad);
    }
    ForwardAD cot() const
    {
        return ForwardAD(1/std::tan(val),-1/(std::sin(val) * std::sin(val)) * grad);
    }
    ForwardAD sec() const
    {
        return ForwardAD(1/std::cos(val),1/std::cos(val) * std::tan(val) * grad);
    }
    ForwardAD cosec() const
    {
        return ForwardAD(1/std::sin(val),-1/(std::sin(val) * std::tan(val)) * grad);
    }
    ForwardAD exp() const
    {
        return ForwardAD(std::exp(val), std::exp(val) * grad);
    }
    ForwardAD const_exp(double constant) const
    {
        if(constant>0)
            return ForwardAD(std::pow(constant, val), std::pow(constant, val) * std::log(constant) * grad);
        else
            return ForwardAD(std::pow(constant, val),NAN); 
    }
    ForwardAD log() const
    {
        if(val>0)
            return ForwardAD(std::log(val), 1/val * grad);
        else 
            return ForwardAD(std::log(val),NAN);
    }
    ForwardAD arcsin() const
    {
        return ForwardAD(std::asin(val),grad*std::pow(1-val*val,-0.5));
    }
    ForwardAD arccos() const
    {
        return ForwardAD(std::acos(val),-grad*std::pow(1-val*val,-0.5));
    }
    ForwardAD arctan() const
    {
        return ForwardAD(std::atan(val),grad*1/(1+val*val));
    }
    ForwardAD sinh() const
    {
        return ForwardAD(std::sinh(val), grad*std::cosh(val));
    }
    ForwardAD cosh() const
    {
        return ForwardAD(std::cosh(val), grad*std::sinh(val));
    }
    ForwardAD tanh() const
    {
        return ForwardAD(std::tanh(val), grad*1/(std::cosh(val) * std::cosh(val)));
    }
    ForwardAD coth() const
    {
        return ForwardAD(1/std::tanh(val), -grad*1/(std::sinh(val) * std::sinh(val)));
    }
    ForwardAD sech() const
    {
        return ForwardAD(1/std::cosh(val), -1/std::cosh(val)*std::tanh(val)*grad);
    }
    ForwardAD cosech() const
    {
        return ForwardAD(1/std::sinh(val), -1/(std::sinh(val)*std::tanh(val))*grad);
    }
    ForwardAD arcsinh() const
    {
        return ForwardAD(std::asinh(val),grad*std::pow(1+val*val,-0.5));
    }
    ForwardAD arccosh() const
    {
        return ForwardAD(std::acosh(val),grad*std::pow(val*val-1,-0.5));
    }
    ForwardAD arctanh() const
    {
        return ForwardAD(std::atanh(val),grad*1/(1-val*val));
    }
};
/* REVERSE AUTOMATIC DIFFERENTIATON */
struct Node 
{
    double val;
    double grad= 0;
    std::function<void()> backward = []() {};
};
class Tape
{
    public:
    std::vector<Node>nodes;
    size_t push(double val, std::function<void()> backward = [](){})
        {
            nodes.push_back({val, 0, backward});
            return nodes.size()-1;
        }

    void clear() 
    {
        nodes.clear();
    }
};
inline Tape global_tape;

struct ReverseAD
{
    size_t index;
    ReverseAD(double val)
    {
        index = global_tape.push(val);
    }
    ReverseAD(size_t idx, bool) : index(idx) {}
    double val() const
    {
        return global_tape.nodes[index].val;
    }
    double grad() const
    {
        return global_tape.nodes[index].grad;
    }
    void backward()
    {
        global_tape.nodes[index].grad = 1;
        for(int i = static_cast<int>(index);i>-1;--i)
        {
            global_tape.nodes[i].backward();
        }
    }
/* Operator Overloading */
    ReverseAD operator+(const ReverseAD& other) const
    {
        size_t idx_1 = index, idx_2 = other.index;
        double res = val() + other.val();
        size_t res_idx = global_tape.push(res, [idx_1, idx_2,res_idx = global_tape.nodes.size()]() 
        {
            global_tape.nodes[idx_1].grad += global_tape.nodes[res_idx].grad;
            global_tape.nodes[idx_2].grad += global_tape.nodes[res_idx].grad;
        });
        return ReverseAD(res_idx,true);
    }
    ReverseAD operator+(double num) const
    {
        size_t idx_1 = index;
        double res = val() + num;
        size_t res_idx = global_tape.push(res, [idx_1,res_idx = global_tape.nodes.size()]() 
        {
            global_tape.nodes[idx_1].grad += global_tape.nodes[res_idx].grad;
        });
        return ReverseAD(res_idx,true);
    }
    friend ReverseAD operator+(double num, const ReverseAD& other)
    {
        size_t idx_2 = other.index;
        double res = num + other.val();
        size_t res_idx = global_tape.push(res, [idx_2,res_idx = global_tape.nodes.size()]() 
        {
            global_tape.nodes[idx_2].grad += global_tape.nodes[res_idx].grad;
        });
        return ReverseAD(res_idx,true);
    }
    ReverseAD operator-(const ReverseAD& other) const
    {
        size_t idx_1 = index, idx_2 = other.index;
        double res = val() - other.val();
        size_t res_idx = global_tape.push(res, [idx_1, idx_2,res_idx = global_tape.nodes.size()]() 
        {
            global_tape.nodes[idx_1].grad += global_tape.nodes[res_idx].grad;
            global_tape.nodes[idx_2].grad -= global_tape.nodes[res_idx].grad;
        });
        return ReverseAD(res_idx,true);
    }
    ReverseAD operator+(double num) const
    {
        size_t idx_1 = index;
        double res = val() - num;
        size_t res_idx = global_tape.push(res, [idx_1,res_idx = global_tape.nodes.size()]() 
        {
            global_tape.nodes[idx_1].grad += global_tape.nodes[res_idx].grad;
        });
        return ReverseAD(res_idx,true);
    }
    friend ReverseAD operator-(double num, const ReverseAD& other)
    {
        size_t idx_2 = other.index;
        double res = num - other.val();
        size_t res_idx = global_tape.push(res, [idx_2,res_idx = global_tape.nodes.size()]() 
        {
            global_tape.nodes[idx_2].grad -= global_tape.nodes[res_idx].grad;
        });
        return ReverseAD(res_idx,true);
    }
};
    
