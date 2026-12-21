#pragma once
#include "mathgrad.hpp"
struct Readings
{
    double expectation = 0;
    double standard_deviation = 0;
};
/*mu \pm sigma helper function*/
inline Readings readings(const std::vector<double>& entries)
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
/*Correlation Matrix Helper Function*/
/*Pearson Coefficient Matrix*/ 
inline std::vector<double> correlation_matrix(const std::vector<double>& data_table) /*User supplies raw data records in column per variable form */
{
    std::vector<double> avg = {0},shifted_arr = {0},sum = {0},corr_mat ={0};
    for(size_t i = 0; i<data_table.size();++i)
    {
        for(size_t j = 0; i<data_table.size();++i)
        {
            avg[i] += data_table[j*data_table.size()+i]/data_table.size();
        }
    }
    for(size_t i = 0; i<data_table.size();++i)
    {
        for(size_t j = 0; i<data_table.size();++i)
        {
            shifted_arr[i*data_table.size()+j] = data_table[i*data_table.size()+j] - avg[i];
        }
    }
    for(size_t i = 0; i<data_table.size();++i)
    {
        for(size_t j = 0; i<data_table.size();++i)
        {
            sum[i] += data_table[j*data_table.size()+i]*data_table[j*data_table.size()+i];
        }
    }
    for(size_t i = 0; i<data_table.size();++i)
    {
        for(size_t j = 0; i<data_table.size();++i)
        {
           for(size_t k = 0; k< data_table.size();++k)
           {
            corr_mat[i*data_table.size() + j] += (shifted_arr[i*data_table.size()+k] * shifted_arr[k*data_table.size()+j])/(std::sqrt(sum[i])*std::sqrt(sum[i+1]));
           }
        }
    }
    return corr_mat;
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
inline Readings second_order_proptg (const std::vector<Readings>& inputs, auto expression,const std::vector<double>& corr_matrix)
{
    
}