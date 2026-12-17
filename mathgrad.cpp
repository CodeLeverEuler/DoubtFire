#include<iostream>
#include<vector>
#include<functional>
#include<cmath>

struct ForwardAD 
{
    double val;
    double grad = 0;
    ForwardAD(double v = 0, double g = 0)
    {
        val = v;
        grad = g;
    }

    ForwardAD operator+(const ForwardAD& other) const
    {
        return ForwardAD(val + other.val, grad + other.grad);
    }
    ForwardAD operator-(const ForwardAD& other) const
    {
        return ForwardAD(val - other.val, grad - other.grad);
    }
    ForwardAD operator*(const ForwardAD& other) const
    {
        return ForwardAD(val * other.val, other.val * grad + val * other.grad);
    }
    ForwardAD operator/(const ForwardAD& other) const
    {
        
    } 

};
