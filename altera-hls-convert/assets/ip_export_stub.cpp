#include <sycl/sycl.hpp>
#include <sycl/ext/intel/fpga_extensions.hpp>
#include "firmware/myproject.h"
int main() {
    sycl::queue q(sycl::ext::intel::fpga_selector_v);
    q.single_task<MyprojectID>(Myproject{}).wait();
    return 0;
}
