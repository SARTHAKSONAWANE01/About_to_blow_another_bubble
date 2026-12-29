#MAX AND MIN 
#mylist = [5,3,9,2,8]
#max = min = mylist[0]
#for i in range(len(mylist)):
#    if mylist[i]>max:
#        max = mylist[i]
#    if mylist[i] < min:
#        min = mylist[i]
#print("max=",max)
#print("min=",min)    


#mylist=[2,4,1,8,9,5,3,7,6]
#for i in range(len(mylist)):
#    for j in range (i+1 ,len(mylist)-1):
#        if mylist[i]==mylist[j]:
#            del mylist[j]
#print(mylist)                

#array  rotation
#arr =[1,2,3,4,5]
#k =2
#arr = arr[k:] + arr[:k]
#print(arr)      

#majority element
#arr = [3,3,4,2,4,4,2,4,4]
#for i in range (len(arr)):
#    count = 0
#    for j in range (len(arr)):
#        if arr[i]==arr[j]:
#            count+=1
#    if count>len(arr)/2:
#        print(arr[i])
#        break

#move zero to the end 
#arr=[0,1,0,3,12]
#for i in range (len(arr)):
#    if arr[i]==0:
#        del arr[i]
#        arr.append(0)
#print(arr)
 
#dutch national flag problem:/ sort the array in single pass output=[0,0,1,1,2,2 ]
#from sympy.polys.polyutils import parallel_dict_from_expr
#arr=[2,0,1,2,1,0]


#find the intersection of three arrays
#A =[1,2,3]
#B =[2,3,4]
#C =[3,4,5]
#for i in range (len(A)):
#    for j in range (len(B)):
#        for k in range (len(C)):
#            if A[i]==B[j]==C[k]:
#               print(A[i])
#                break

#maximun consecutive one output = 4
#arr=[1,1,0,1,1,1,0,1,1,1,1]
#count=0
#max=0
#for i in range(len(arr)):
#    if arr[i]==1:
#        count+=1
#    else:
#        count=0
#    if count>=max:
#        max=count
#print(max)

#palidrome using slicing arr
#arr=[1,2,3,2,1]
#if arr == arr[::-1]:
#    print("palindrome")
#else:
#    print("not a palindrome")


#merge sort 
#A=[1,3,5]
#B=[2,6,9]
#C=A+B
#C.sort()
#print(C) 

#write a fun to count how many times a specific element appears in list O/P=3
#A=[1,2,2,3,4,2]
#count = 0
#k = int(input("enter the element to be counted"))
#for i in range(len(A)):
#    if A[i]== k :
#        count+=1
#print(count)

# count a substring in a string string= abababab substring= user input
#string = "ababab"
#substring = input("enter string")
#count = 0
#for i in range(len(string)):
#    if string[i:i+len(substring)]==substring:
#        count+=1
#print(count)