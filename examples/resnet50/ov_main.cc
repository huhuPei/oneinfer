#include <string>
#include <cassert>
#include <memory>
#include <chrono>
#include <iostream>
#include <thread>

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
    // enable double buffer
    config.slots_count = 2;
    std::unique_ptr<of::InferSession> infer_session;
    infer_session.reset(of::NewOvInferSession(config));

    std::string ppm_path = "data/resnet50/airliner.ppm";
    auto ppm = of::ReadPPMFile(ppm_path);

    int iterations = 10;
    int delay_ms = 10;
    auto sync_start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
      auto input_tensor = infer_session->GetTensorView("gpu_0/data_0");
      // In order to make the effect of reducing infer delay in async more obvious, 
      // explicitly increase the delay of preprocessing.
      std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
      preprocess(ppm, input_tensor);
      
      infer_session->Infer();
      
      auto output_tensor = infer_session->GetTensorView("gpu_0/softmax_1");
      of::Classification class_result = postprocess(output_tensor); 
      infer_session->Processed();
      std::cout << "class id=" << class_result.class_id 
                << " confidence=" << class_result.confidence << '\n';
      assert(class_result.class_id == 404 && 
             class_result.confidence > 0.5f);
    }
    auto sync_stop = std::chrono::steady_clock::now();
    auto sync_total = std::chrono::duration_cast<std::chrono::milliseconds>(sync_stop - sync_start).count();
    std::cout << "[Sync:" << iterations << " iters]" 
              << "Total cost " << sync_total << "ms" << '\n';
    std::cout << '\n';

    int slot = 0;
    auto async_start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
      // wait last infer result for the slot
      infer_session->SetSlot(slot);
      if (infer_session->IsPending()) {
        infer_session->Wait();
        // Post-processs          
        auto output_tensor = infer_session->GetTensorView("gpu_0/softmax_1");
        of::Classification class_result = postprocess(output_tensor); 
        infer_session->Processed();
        std::cout << "class id=" << class_result.class_id 
                  << " confidence=" << class_result.confidence << '\n';
        assert(class_result.class_id == 404 && 
              class_result.confidence > 0.5f);
      }
      auto input_tensor = infer_session->GetTensorView("gpu_0/data_0");
      std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
      preprocess(ppm, input_tensor);
      infer_session->InferAsync();
      // rotate to next slot
      slot = (slot + 1) & 1;
    }

    // check if any unprocessed infer
    for (int slot = 0; slot < 2; ++slot) {
      infer_session->SetSlot(slot);
      if (infer_session->IsPending()) {
        infer_session->Wait();
        auto output_tensor = infer_session->GetTensorView("gpu_0/softmax_1");
        of::Classification class_result = postprocess(output_tensor); 
        infer_session->Processed();
        std::cout << "class id=" << class_result.class_id 
                  << " confidence=" << class_result.confidence << '\n';
        assert(class_result.class_id == 404 && 
              class_result.confidence > 0.5f);
      }
    }
    auto async_stop = std::chrono::steady_clock::now();
    auto async_total = std::chrono::duration_cast<std::chrono::milliseconds>(async_stop - async_start).count();
    std::cout << "[Async:" << iterations << " iters]" 
              << "Total cost " << async_total << "ms" << '\n';
  } catch(const std::exception& exp) {
    fprintf(stderr, "Error: %s\n", exp.what());
    return 1;
  }
}
