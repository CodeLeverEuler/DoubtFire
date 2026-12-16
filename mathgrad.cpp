#include<iostream>
#include<vector>
#include<functional>
#include<cmath>

struct Node
{
    double val = 0;
    double grad = 0;
    std::function<void()> backward;
};

struct Tape
{
    std::vector<Node> nodes;
    size_t push;
};
