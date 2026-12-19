#pragma once
#include<vector>
#include<functional>
#include<cmath>
#include<cstddef>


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
        return ForwardAD(std::pow(constant, val), std::pow(constant, val) * std::log(constant) * grad);
    }
    ForwardAD log() const
    {
        return ForwardAD(std::log(val), 1/val * grad);
    }
    ForwardAD arcsin() const
    {
        return ForwardAD(std::asin(val),grad / std::sqrt(1-val*val));
    }
    ForwardAD arccos() const
    {
        return ForwardAD(std::acos(val),-grad / std::sqrt(1-val*val));
    }
    ForwardAD arctan() const
    {
        return ForwardAD(std::atan(val),grad*1/(1+val*val));
    }
    ForwardAD sinh() const
    {
        return ForwardAD(std::sinh(val), grad * std::cosh(val));
    }
    ForwardAD cosh() const
    {
        return ForwardAD(std::cosh(val), grad * std::sinh(val));
    }
    ForwardAD tanh() const
    {
        return ForwardAD(std::tanh(val), grad * 1 / (std::cosh(val) * std::cosh(val)));
    }
    ForwardAD coth() const
    {
        return ForwardAD(1/std::tanh(val), -grad * 1 / (std::sinh(val) * std::sinh(val)));
    }
    ForwardAD sech() const
    {
        return ForwardAD(1/std::cosh(val), -1 / std::cosh(val)*std::tanh(val)*grad);
    }
    ForwardAD cosech() const
    {
        return ForwardAD(1/std::sinh(val), -1/(std::sinh(val)*std::tanh(val))*grad);
    }
    ForwardAD arcsinh() const
    {
        return ForwardAD(std::asinh(val),grad / std::sqrt(1+val*val));
    }
    ForwardAD arccosh() const
    {
        return ForwardAD(std::acosh(val),grad / std::sqrt(val*val-1));
    }
    ForwardAD arctanh() const
    {
        return ForwardAD(std::atanh(val),grad *1 / (1-val*val));
    }
};
/* REVERSE AUTOMATIC DIFFERENTIATON */
enum class Op
{
    Leaf,
    Add, AddConst,
    Sub, SubConst, ConstSub,
    Mul, MulConst,
    Div, DivConst, ConstDiv,
    Sin, Cos, Tan, Cot, Sec, Cosec,
    Pow, Const_Exp, Exp, Log,
    Arcsin, Arccos, Arctan,
    Sinh, Cosh, Tanh, Coth, Sech, Cosech,
    Arcsinh, Arccosh, Arctanh
};
struct Node
{
    double val;
    double grad = 0;
    Op op = Op::Leaf;
    size_t idx_1 =0 ,idx_2 =0;
    double num = 0; 
};
class Tape
{
    public:
    std::vector<Node> nodes;
    size_t push(double val, Op op = Op::Leaf, size_t idx_1 = 0, size_t idx_2 = 0, double num = 0)
    {
        nodes.push_back({val,0,op,idx_1,idx_2,num});
        return nodes.size() - 1;
    }
    void clear()
    {
        nodes.clear();
    }
     void backward_step(size_t idx)
    {
        Node& res = nodes[idx];
        switch(res.op)
        {
            case Op::Leaf: break;

            case Op::Add:
                nodes[res.idx_1].grad += res.grad;
                nodes[res.idx_2].grad += res.grad;
                break;
            case Op::AddConst:
                nodes[res.idx_1].grad += res.grad;
                break;

            case Op::Sub:
                nodes[res.idx_1].grad += res.grad;
                nodes[res.idx_2].grad -= res.grad;
                break;
            case Op::SubConst:
                nodes[res.idx_1].grad += res.grad;
                break;
            case Op::ConstSub:
                nodes[res.idx_1].grad -= res.grad;
                break;

            case Op::Mul:
                nodes[res.idx_1].grad += res.grad * nodes[res.idx_2].val;
                nodes[res.idx_2].grad += res.grad * nodes[res.idx_1].val;
                break;
            case Op::MulConst:
                nodes[res.idx_1].grad += res.grad * res.num;
                break;

            case Op::Div:
            {
                nodes[res.idx_1].grad += res.grad / nodes[res.idx_2].val;
                nodes[res.idx_2].grad -= res.grad * nodes[res.idx_1].val / (nodes[res.idx_2].val * nodes[res.idx_2].val);
                break;
            }
            case Op::DivConst:
                nodes[res.idx_1].grad += res.grad / res.num;
                break;
            case Op::ConstDiv:
            {
                nodes[res.idx_1].grad -= res.grad * res.num / (nodes[res.idx_1].val * nodes[res.idx_1].val);
                break;
            }

            case Op::Sin:
                nodes[res.idx_1].grad += std::cos(nodes[res.idx_1].val) * res.grad;
                break;
            case Op::Cos:
                nodes[res.idx_1].grad -= std::sin(nodes[res.idx_1].val) * res.grad;
                break;
            case Op::Tan:
            {
                nodes[res.idx_1].grad += res.grad / (std::cos(nodes[res.idx_1].val) * std::cos(nodes[res.idx_1].val));
                break;
            }
            case Op::Cot:
            {
                nodes[res.idx_1].grad -= res.grad / (std::sin(nodes[res.idx_1].val) * std::sin(nodes[res.idx_1].val));
                break;
            }
            case Op::Sec:
                nodes[res.idx_1].grad += res.grad * res.val * std::tan(nodes[res.idx_1].val);
                break;
            case Op::Cosec:
                nodes[res.idx_1].grad -= res.grad * res.val / std::tan(nodes[res.idx_1].val);
                break;

            case Op::Pow:
                nodes[res.idx_1].grad += res.grad * res.num * std::pow(nodes[res.idx_1].val, res.num - 1);
                break;
            case Op::Const_Exp:
                nodes[res.idx_1].grad += res.grad * std::pow(res.num, nodes[res.idx_1].val) * std::log(res.num);
                break;
            case Op::Exp:
                nodes[res.idx_1].grad += res.grad * res.val;
                break;
            case Op::Log:
                nodes[res.idx_1].grad += res.grad / nodes[res.idx_1].val;
                break;

            case Op::Arcsin:
            {
                nodes[res.idx_1].grad += res.grad / std::sqrt(1 - nodes[res.idx_1].val * nodes[res.idx_1].val);
                break;
            }
            case Op::Arccos:
            {
                nodes[res.idx_1].grad -= res.grad / std::sqrt(1 - nodes[res.idx_1].val * nodes[res.idx_1].val);
                break;
            }
            case Op::Arctan:
            {
                nodes[res.idx_1].grad += res.grad / (1 + nodes[res.idx_1].val * nodes[res.idx_1].val);
                break;
            }

            case Op::Sinh:
                nodes[res.idx_1].grad += std::cosh(nodes[res.idx_1].val) * res.grad;
                break;
            case Op::Cosh:
                nodes[res.idx_1].grad += std::sinh(nodes[res.idx_1].val) * res.grad;
                break;
            case Op::Tanh:
            {
                nodes[res.idx_1].grad += res.grad / (std::cosh(nodes[res.idx_1].val) * std::cosh(nodes[res.idx_1].val));
                break;
            }
            case Op::Coth:
            {
                nodes[res.idx_1].grad -= res.grad / (std::sinh(nodes[res.idx_1].val) * std::sinh(nodes[res.idx_1].val));
                break;
            }
            case Op::Sech:
                nodes[res.idx_1].grad -= res.grad * res.val * std::tanh(nodes[res.idx_1].val);
                break;
            case Op::Cosech:
                nodes[res.idx_1].grad -= res.grad * res.val / std::tanh(nodes[res.idx_1].val);
                break;

            case Op::Arcsinh:
            {
                nodes[res.idx_1].grad += res.grad / std::sqrt(1 + nodes[res.idx_1].val * nodes[res.idx_1].val);
                break;
            }
            case Op::Arccosh:
            {
                nodes[res.idx_1].grad += res.grad / std::sqrt(nodes[res.idx_1].val * nodes[res.idx_1].val - 1);
                break;
            }
            case Op::Arctanh:
            {
                nodes[res.idx_1].grad += res.grad / (1 - nodes[res.idx_1].val * nodes[res.idx_1].val);
                break;
            }
        }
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
        for(int i = static_cast<int>(index); i > -1; --i)
        {
            global_tape.backward_step(static_cast<size_t>(i));
        }
    }
    private:
    static ReverseAD unary(double res, Op op, size_t idx_1, double num = 0)
    {
        return ReverseAD(global_tape.push(res, op, idx_1, 0, num), true);
    }
    static ReverseAD binary(double res, Op op, size_t idx_1, size_t idx_2)
    {
        return ReverseAD(global_tape.push(res, op, idx_1, idx_2), true);
    }
/* Operator Overloading */
    public:
    ReverseAD operator+(const ReverseAD& other) const 
    { 
        return binary(val() + other.val(), Op::Add, index, other.index); 
    }
    ReverseAD operator+(double num) const             
    { 
        return unary(val() + num, Op::AddConst, index, num); 
    }
    friend ReverseAD operator+(double num, const ReverseAD& other) 
    { 
        return unary(num + other.val(), Op::AddConst, other.index, num); 
    }
    ReverseAD operator-(const ReverseAD& other) const 
    { 
        return binary(val() - other.val(), Op::Sub, index, other.index); 
    }
    ReverseAD operator-(double num) const             
    { 
        return unary(val() - num, Op::SubConst, index, num); 
    }
    friend ReverseAD operator-(double num, const ReverseAD& other) 
    { 
        return unary(num - other.val(), Op::ConstSub, other.index, num); 
    }

    ReverseAD operator*(const ReverseAD& other) const 
    { 
        return binary(val() * other.val(), Op::Mul, index, other.index); 
    }
    ReverseAD operator*(double num) const             
    { 
        return unary(val() * num, Op::MulConst, index, num); 
    }
    friend ReverseAD operator*(double num, const ReverseAD& other) 
    { 
        return unary(num * other.val(), Op::MulConst, other.index, num); 
    }
    ReverseAD operator/(const ReverseAD& other) const 
    { 
        return binary(val() / other.val(), Op::Div, index, other.index); 
    }
    ReverseAD operator/(double num) const             
    { 
        return unary(val() / num, Op::DivConst, index, num); 
    }
    friend ReverseAD operator/(double num, const ReverseAD& other) 
    { 
        return unary(num / other.val(), Op::ConstDiv, other.index, num); 
    }
/* Function Overloading */
    ReverseAD sin() const     
    { 
        return unary(std::sin(val()),Op::Sin,index); 
    }
    ReverseAD cos() const     
    { 
        return unary(std::cos(val()),Op::Cos,index); 
    }
    ReverseAD tan() const     
    { 
        return unary(std::tan(val()),Op::Tan,index); 
    }
    ReverseAD cot() const     
    { 
        return unary(1 / std::tan(val()),Op::Cot,index); 
    }
    ReverseAD sec() const     
    { 
        return unary(1 / std::cos(val()),Op::Sec,index); 
    }
    ReverseAD cosec() const   
    { 
        return unary(1 / std::sin(val()),   Op::Cosec,   index); 
    }
    ReverseAD pow(double exponent) const 
    { 
        return unary(std::pow(val(), exponent), Op::Pow, index, exponent); 
    }
    ReverseAD const_exp(double num) const 
    { 
        return unary(std::pow(num, val()), Op::Const_Exp, index, num); 
    }
    ReverseAD exp() const
    {
        return unary(std::exp(val()), Op::Exp, index);
    }

    ReverseAD log() const
    {
        return unary(std::log(val()), Op::Log, index);
    }

    ReverseAD arcsin() const
    {
        return unary(std::asin(val()), Op::Arcsin, index);
    }

    ReverseAD arccos() const
    {
        return unary(std::acos(val()), Op::Arccos, index);
    }

    ReverseAD arctan() const
    {
        return unary(std::atan(val()), Op::Arctan, index);
    }

    ReverseAD sinh() const
    {
        return unary(std::sinh(val()), Op::Sinh, index);
    }

    ReverseAD cosh() const
    {
        return unary(std::cosh(val()), Op::Cosh, index);
    }

    ReverseAD tanh() const
    {
        return unary(std::tanh(val()), Op::Tanh, index);
    }

    ReverseAD coth() const
    {
        return unary(1 / std::tanh(val()), Op::Coth, index);
    }

    ReverseAD sech() const
    {
        return unary(1 / std::cosh(val()), Op::Sech, index);
    }

    ReverseAD cosech() const
    {
        return unary(1 / std::sinh(val()), Op::Cosech, index);
    }

    ReverseAD arcsinh() const
    {
        return unary(std::asinh(val()), Op::Arcsinh, index);
    }

    ReverseAD arccosh() const
    {
        return unary(std::acosh(val()), Op::Arccosh, index);
    }

    ReverseAD arctanh() const
    {
        return unary(std::atanh(val()), Op::Arctanh, index);
    }

};
