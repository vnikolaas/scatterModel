#!/usr/bin/python3
''' This is a stub python script that can
    be used as a starting point for writing
    a program.

    JTA 9-6-2023  First method (first_reflection) and
                  base coding.

    '''

import math

def first_reflection(offset, diameter):
    ''' Find the angle of scatter for first reflection
        events from a sphere.

        An incident ray is directed along the x-axis, a
        distance offset from the centerline.

        offset == distance of incident ray from the axis
        diameter == sphere diameter
        '''

    angle_of_incidence = math.asin(offset/diameter)

    angle_of_scatter = math.pi - 2.0 * angle_of_incidence

    return angle_of_scatter

def my_main():
    ''' This is the main method, call methods from here
        for testing and development. '''

    a_diameter = 1.0
    offset_distance = 0.5

    scatter_angle = first_reflection(offset_distance, a_diameter)

    print("Sphere Diameter:    ", a_diameter)
    print("Offset Distance:    ", offset_distance)
    print("Scatter Angle  :    ", math.degrees(scatter_angle))

if __name__ == '__main__':

    my_main()
