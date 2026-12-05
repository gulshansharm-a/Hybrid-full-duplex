#include <cstdint>
#include <new>
#include "modules/audio_processing/include/audio_processing.h"

namespace {
struct Processor {
    rtc::scoped_refptr<webrtc::AudioProcessing> apm = webrtc::AudioProcessingBuilder().Create();
    const webrtc::StreamConfig mono{48000, 1};
    int16_t render_out[480];
};
}

extern "C" void* vani_apm_create(int suppress_noise) noexcept {
    try {
        auto* p = new Processor;
        webrtc::AudioProcessing::Config config;
        config.echo_canceller.enabled = true;
        config.echo_canceller.mobile_mode = false;  // Desktop EchoCanceller3.
        config.high_pass_filter.enabled = true;
        config.noise_suppression.enabled = suppress_noise != 0;
        config.noise_suppression.level = webrtc::AudioProcessing::Config::NoiseSuppression::kHigh;
        p->apm->ApplyConfig(config);
        return p;
    } catch (...) {
        return nullptr;
    }
}

extern "C" int vani_apm_process(void* state, const int16_t* mic, const int16_t* render,
                                 int delay_ms, int16_t* clean) noexcept {
    auto& p = *static_cast<Processor*>(state);
    int rc = p.apm->ProcessReverseStream(render, p.mono, p.mono, p.render_out);
    if (rc != 0) return rc;
    p.apm->set_stream_delay_ms(delay_ms);
    return p.apm->ProcessStream(mic, p.mono, p.mono, clean);
}

extern "C" void vani_apm_destroy(void* state) noexcept {
    delete static_cast<Processor*>(state);
}
