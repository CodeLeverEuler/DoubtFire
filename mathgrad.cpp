#include<iostream>
#include<vector>
#include<functional>
#include<cmath>
#define PI 3.141592653590

struct ForwardAD 
{
    double val;
    double grad = 0;
    ForwardAD(double v = 0, double g = 0)
    {
        val = v;
        grad = g;
    }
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
        return ForwardAD(1/std::sin(val),-1/std::sin(val) * std::tan(val) * grad);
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
};
