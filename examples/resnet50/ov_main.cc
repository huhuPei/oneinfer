#include <string>
#include <cassert>
#include <memory>
#include <chrono>
#include <iostream>

#include "resnet_process.h"
#include "oneinfer/infersession.h"
#include "oneinfer/tensor_view.h"

namespace of = oneinfer;

struct ResnetPreprocess {
  void operator()(const of::Ppm& ppm, const of::TensorView& tensor) {
    assert(tensor.GetShape().size() == 4 && "Tesnor shape is not 4 dims.");
    if (ppm.height != tensor.GetDim(2) || 
        ppm.width != tensor.GetDim(3)) {
      throw std::invalid_argument("Ppm image size is inconsistent with tensor shape.");
    }
    PreprocessPPM(ppm, tensor.Data<float>());
  }
};

struct ResnetPostprocess {
  of::Classification operator()(const of::TensorView& tensor){
    return of::GetClass(tensor.Data<float>(), tensor.GetShape());
  }
};

int main () {
  try {
    ResnetPreprocess preprocess;
    ResnetPostprocess postprocess;
    of::OvAppConfig config;
    std::unique_ptr<of::InferSession> infer_session;
    infer_session.reset(of::NewOvInferSession(config));

    std::string ppm_path = "data/resnet50/airliner.ppm";
    auto ppm = of::ReadPPMFile(ppm_path);
    
    auto sync_start = std::chrono::steady_clock::now();
    auto input_tensor = infer_session->GetTensorView("gpu_0/data_0");
    preprocess(ppm, input_tensor);
    
    infer_session->Infer();
    
    auto output_tensor = infer_session->GetTensorView("gpu_0/softmax_1");
    of::Classification class_result = postprocess(output_tensor);
    std::cout << "class id=" << class_result.class_id 
              << " confidence=" << class_result.confidence << '\n';
    assert(class_result.class_id == 404 && 
          class_result.confidence > 0.5f);
    auto sync_stop = std::chrono::steady_clock::now();
    auto sync_total = std::chrono::duration_cast<std::chrono::milliseconds>(sync_stop - sync_start).count();
    std::cout << "Total cost " << sync_total << "ms" << '\n';

  } catch(const std::exception& exp) {
    fprintf(stderr, "Error: %s\n", exp.what());
    return 1;
  }
}
