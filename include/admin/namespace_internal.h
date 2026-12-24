/**
 * @file namespace_internal.h
 * @brief Naming rules shared by namespaces and collections; not part of the public API.
 */
#ifndef GIGAVECTOR_GV_NAMESPACE_INTERNAL_H
#define GIGAVECTOR_GV_NAMESPACE_INTERNAL_H

/** @brief 1 if @p name is 1..63 chars of [A-Za-z0-9_-], else 0. */
int namespace_name_valid(const char *name);

#endif
