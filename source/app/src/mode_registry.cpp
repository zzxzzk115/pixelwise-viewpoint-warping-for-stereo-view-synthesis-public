// Registry of the application modes, keyed by name.
#include "mode_registry.hpp"

namespace pvw
{
    ModeRegistry& ModeRegistry::instance()
    {
        static ModeRegistry s_Instance;
        return s_Instance;
    }

    void ModeRegistry::registerMode(std::string name, Factory factory)
    {
        m_Names.push_back(name);
        m_Factories.emplace(std::move(name), std::move(factory));
    }

    ModePtr ModeRegistry::create(const std::string& name) const
    {
        const auto it = m_Factories.find(name);
        return it != m_Factories.end() ? it->second() : nullptr;
    }

    ModeRegistrar::ModeRegistrar(const char* name, ModeRegistry::Factory factory)
    {
        ModeRegistry::instance().registerMode(name, std::move(factory));
    }
} // namespace pvw
