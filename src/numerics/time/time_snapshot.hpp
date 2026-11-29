#pragma once

#include <Eigen/Core>

struct TimeSnapshot {
    double t;
    Eigen::VectorXd u;
};
