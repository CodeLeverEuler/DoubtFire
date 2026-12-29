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
    double mu,s,sum = 0;
    for (size_t i = 0; i < entries.size(); ++i)
    {
        sum+=entries[i];
    }
    mu = sum/entries.size();
    sum = 0; 
    for(size_t i = 0; i < entries.size(); ++i)
    {
        sum += (entries[i]-mu) * (entries[i]-mu);
    }
    s = std::sqrt(sum/(entries.size()-1));
    return {mu,s};
}
/*Correlation Matrix Helper Function*/
inline std::vector<double> correlation_matrix(const std::vector<double>& data_table, size_t data_rows, size_t data_cols) /*User supplies raw data records in column per variable form */
{
    std::vector<double> avg(data_cols,0), shifted_arr(data_rows*data_cols, 0), sum(data_cols,0), corr_mat(data_cols*data_cols, 0);
    for(size_t i = 0; i<data_cols;++i)
    {
        for(size_t j = 0; j<data_rows;++j)
        {
            avg[i] += data_table[j*data_cols+i]/data_rows;
        }
    }
    for(size_t i = 0; i<data_cols;++i)
    {
        for(size_t j = 0; j<data_rows;++j)
        {
            shifted_arr[j*data_cols+i] = data_table[j*data_cols+i] - avg[i];
        }
    }
    for(size_t i = 0; i<data_cols;++i)
    {
        for(size_t j = 0; j<data_rows;++j)
        {
            sum[i] += shifted_arr[j*data_cols+i]*shifted_arr[j*data_cols+i];
        }
    }
    /*Pearson Coefficient Matrix*/ 
    for(size_t i = 0; i<data_cols;++i)
    {
        for(size_t j = 0; j<data_cols;++j)
        {
            if(i==j)
            {
                corr_mat[i*data_cols+j] = 1; 
            }
            else
            {
                for(size_t k = 0;k<data_rows;++k)
                {
                    corr_mat[i*data_cols+j] += shifted_arr[k*data_cols+i]*shifted_arr[k*data_cols+j]/(std::sqrt(sum[i])*std::sqrt(sum[j]));
                }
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