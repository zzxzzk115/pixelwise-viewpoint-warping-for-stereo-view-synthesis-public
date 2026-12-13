/*
 * Name-to-factory registry of the application's modes.
 */
#pragma once

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "mode.hpp"

namespace pvw
{
    class ModeRegistry
    {
    public:
        using Factory = std::function<ModePtr()>;

        static ModeRegistry& instance();

        void registerMode(std::string name, Factory factory);

        [[nodiscard]] ModePtr                         create(const std::string& name) const;
        [[nodiscard]] const std::vector<std::string>& names() const { return m_Names; }

    private:
        std::vector<std::string>                 m_Names; // registration order (GUI list)
        std::unordered_map<std::string, Factory> m_Factories;
    };

    // Static registration helper:
    //   PVW_REGISTER_MODE("debug", DebugMode);
    struct ModeRegistrar
    {
        ModeRegistrar(const char* name, ModeRegistry::Factory factory);
    };

#define PVW_REGISTER_MODE(name, Type) \
    static const ::pvw::ModeRegistrar s_registrar_##Type \
    { \
        name, [] { return ::pvw::ModePtr {new Type {}}; } \
    }
} // namespace pvw
