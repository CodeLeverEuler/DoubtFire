#pragma once
#include "mathgrad.hpp"
struct Readings
{
    double expectation = 0;
    double standard_deviation = 0;
};
inline Readings readings(std::vector<double>& entries)
{
    double mu,s,sum =0;
    for (size_t i = 0; i < entries.size(); ++i)
    {
        sum+=entries[i];
    }
    mu = sum/entries.size();
    sum = 0; 
    for(size_t i = 0; i < entries.size(); ++i)
    {
        sum+= (entries[i]-mu) * (entries[i]-mu);
    }
    s = std::sqrt(sum/(entries.size()-1));
    return {mu,s};
}
/* First Order Propagator */
inline Readings first_order_proptg (const std::vector<Readings>& inputs, auto expression,const std::vector<double>& corr_matrix) /* User passes expression as a lambda function */
{
    global_tape.clear();
    std::vector<ReverseAD> input_nodes_expec;
    for(size_t i = 0; i < inputs.size(); ++i)
    {
        input_nodes_expec.push_back(inputs[i].expectation);
    }
    ReverseAD f = expression(input_nodes_expec);
    f.backward();
    std::vector<double> J;
    for(size_t i = 0; i <inputs.size();++i)
    {
        J.push_back(input_nodes_expec[i].grad());
    }
    double sd_final = 0;
    for(size_t i = 0; i< inputs.size();++i)
    {
        for(size_t j = 0; j < inputs.size(); ++j)
        {
            sd_final += J[i] * corr_matrix[i*inputs.size()+j] * inputs[i].standard_deviation * inputs[j].standard_deviation * J[j];
        }
    }
    sd_final = std::sqrt(sd_final);
    return {f.val(),sd_final};
}