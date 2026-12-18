#include <obs.h>
#include <array>
#include <cstring>
#include <filesystem>

int main(int argc, char** argv)
{
    if (argc != 3 || !std::filesystem::is_regular_file(
            std::filesystem::path(argv[2]) / "sight-mlvc.effect") ||
        !obs_startup("en-US", nullptr, nullptr))
        return 1;

    obs_module_t* module = nullptr;
    bool ok = obs_open_module(&module, argv[1], argv[2]) == MODULE_SUCCESS &&
              obs_init_module(module);
    if (ok) {
        std::array<const char*, 2> filters{
            "lll.sight.mlvc_filter", "lll.sight.mlvc_encoder_filter"};
        const char* id = nullptr;
        for (size_t i = 0; obs_enum_filter_types(i, &id); ++i)
            for (auto& filter : filters)
                if (filter && std::strcmp(filter, id) == 0)
                    filter = nullptr;
        bool decoder = false;
        for (size_t i = 0; obs_enum_input_types(i, &id); ++i)
            decoder |= std::strcmp(id, "lll.sight.mlvc_decoder_source") == 0;
        ok = !filters[0] && !filters[1] && decoder;
    }
    obs_shutdown();
    return ok ? 0 : 2;
}
