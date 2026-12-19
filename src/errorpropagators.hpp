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
        mu = sum/entries.size();
    }
    sum = 0; 
    for(size_t i = 0; i < entries.size()    ; ++i)
    {
        sum+= (entries[i]-mu) * (entries[i]-mu);
    }
    s = sqrt(sum/(entries.size()-1));
    return {mu,s};
}