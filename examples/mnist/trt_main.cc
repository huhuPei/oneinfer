#include <memory>
#include <iostream>
#include <cassert>
#include <cstdlib>
#include <ctime>

#include "mnist_process.h"
#include "oneinfer/infersession.h"
#include "oneinfer/tensor_view.h"

namespace of = oneinfer;

struct MnistPreprocess {
  void operator()(const of::Pgm& pgm, const of::TensorView& tensor) {  
    assert(tensor.GetShape().size() == 4 && "Tesnor shape is not 4 dims.");
    if (pgm.height!= tensor.GetShape()[2] || 
        pgm.width != tensor.GetShape()[3]) {
      throw std::invalid_argument("Pgm image size is inconsistent with tensor shape.");
    }
    PreprocessPGM(pgm, tensor.Data<float>());
  }
};

struct MnistPostprocess {
  of::Classification operator()(const of::TensorView& tensor){
    return of::GetClassWithSoftmax(tensor.Data<float>(), tensor.GetShape());
  }
};

int main() {
  try {
    MnistPreprocess preprocess;
    MnistPostprocess postprocess;
    of::TrtAppConfig config;
    std::unique_ptr<of::InferSession> infer_session;
    infer_session.reset(of::NewTrtInferSession(config));
  
    std::cout << "Mnist infer start..." << '\n';
    srand(unsigned(time(nullptr)));
    int target_cls_id = rand() % 10;
    std::string pgm_path = "data/mnist/" + std::to_string(target_cls_id) + ".pgm";
    auto pgm = of::ReadPGMFile(pgm_path);
    
    auto input_tensor = infer_session->GetTensorView("input3"); 
    preprocess(pgm, input_tensor);
    infer_session->Infer();
    auto output_tensor = infer_session->GetTensorView("Plus214_Output_0");
    auto classification = postprocess(output_tensor);
    
    assert(classification.class_id == target_cls_id && 
           classification.confidence > 0.9f);
    std::cout << "class id=" << classification.class_id 
              << " confidence=" << classification.confidence << '\n';
    std::cout << "Mnist infer finish... " << '\n';
  } catch(const std::exception& exp) {
    fprintf(stderr, "Error: %s\n", exp.what());
    return 1;
  }
}
