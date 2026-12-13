#include <string>
#include <cassert>
#include <memory>

#include "resnet_process.h"
#include "oneinfer/infersession.h"
#include "oneinfer/tensor_view.h"

namespace of = oneinfer;

struct RestnetPreprocess {
  void operator()(const of::Ppm& ppm, const of::TensorView& tensor) {
    assert(tensor.GetShape().size() == 4 && "Tesnor shape is not 4 dims.");
    if (ppm.height != tensor.GetDim(2) || 
        ppm.width != tensor.GetDim(3)) {
      throw std::invalid_argument("Ppm image size is inconsistent with tensor shape.");
    }
    PreprocessPPM(ppm, tensor.Data<float>());
  }
};

struct RestnetPostprocess {
  of::Classification operator()(const of::TensorView& tensor){
    return of::GetClass(tensor.Data<float>(), tensor.GetShape());
  }
};

int main () {
  try {
    RestnetPreprocess preprocess;
    RestnetPostprocess postprocess;
    of::OvAppConfig config;
    config.export_ir = true;
    std::unique_ptr<of::InferSession> infer_session;
    infer_session.reset(of::NewOvInferSession(config));

    std::string ppm_path = "data/resnet50/airliner.ppm";
    auto ppm = of::ReadPPMFile(ppm_path);
    
    auto input_tensor = infer_session->GetTensorView("gpu_0/data_0");
    preprocess(ppm, input_tensor);

    infer_session->Infer();

    auto output_tensor = infer_session->GetTensorView("gpu_0/softmax_1");
    of::Classification class_result = postprocess(output_tensor);
    
    printf("class id=%d, confidence=%f\n", class_result.class_id, 
                                          class_result.confidence);
    assert(class_result.class_id == 404 && 
          class_result.confidence > 0.5f);
  } catch(const std::exception& exp) {
    fprintf(stderr, "Error: %s\n", exp.what());
    return 1;
  }
}
